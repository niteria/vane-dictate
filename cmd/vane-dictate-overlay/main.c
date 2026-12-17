// vane-dictate-overlay: lightweight Wayland layer-shell floating live-preview
// HUD for vane-dictate. Shows live animated mic waveform bars and streaming
// partial transcription from the Apple Neural Engine without stealing focus.
//
// Zero CPU and completely hidden when phase == "idle".
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <gtk-layer-shell.h>
#include <gtk/gtk.h>
#include <math.h>
#include <pango/pangocairo.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define TRAIL_LEN 14
#define MAX_TEXT_LEN 2048
#define LINE_BUF_LEN 8192

typedef struct {
    GtkWidget *window;
    GtkWidget *canvas;

    char sock_path[256];
    int sock_fd;
    GIOChannel *io_chan;
    guint io_watch_id;
    guint anim_timer_id;
    guint reconnect_timer_id;

    char line_buf[LINE_BUF_LEN];
    size_t line_len;

    char phase[32];
    char partial_text[MAX_TEXT_LEN];
    char last_error[256];
    bool model_loaded;
    bool model_loading;
    double audio_level;
    double elapsed_s;

    double trail[TRAIL_LEN];
    double anim_tick;
    bool visible;
    int cur_width;
    int cur_height;
} OverlayApp;

static void default_socket_path(char *out, size_t out_sz) {
    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] != '\0') {
        snprintf(out, out_sz, "%s/vane-dictate/control.sock", xdg);
    } else {
        snprintf(out, out_sz, "/tmp/vane-dictate-%d/control.sock", (int)getuid());
    }
}

// Minimal JSON field extractors for flat StateSnapshot objects.
static const char *find_json_key(const char *json, const char *key) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

static bool parse_json_bool(const char *json, const char *key, bool fallback) {
    const char *p = find_json_key(json, key);
    if (!p) return fallback;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return fallback;
}

static double parse_json_double(const char *json, const char *key, double fallback) {
    const char *p = find_json_key(json, key);
    if (!p) return fallback;
    char *end = NULL;
    double v = strtod(p, &end);
    return (end != p) ? v : fallback;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static size_t encode_utf8(unsigned int cp, char *dst, size_t avail) {
    if (cp <= 0x7F && avail >= 1) {
        dst[0] = (char)cp;
        return 1;
    } else if (cp <= 0x7FF && avail >= 2) {
        dst[0] = (char)(0xC0 | (cp >> 6));
        dst[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp <= 0xFFFF && avail >= 3) {
        dst[0] = (char)(0xE0 | (cp >> 12));
        dst[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else if (cp <= 0x10FFFF && avail >= 4) {
        dst[0] = (char)(0xF0 | (cp >> 18));
        dst[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        dst[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        dst[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    return 0;
}

static void parse_json_string(const char *json, const char *key, char *out, size_t out_sz) {
    out[0] = '\0';
    const char *p = find_json_key(json, key);
    if (!p || *p != '"') return;
    p++;
    size_t w = 0;
    while (*p && *p != '"' && w + 1 < out_sz) {
        if (*p == '\\' && p[1]) {
            p++;
            switch (*p) {
                case '"': out[w++] = '"'; p++; break;
                case '\\': out[w++] = '\\'; p++; break;
                case '/': out[w++] = '/'; p++; break;
                case 'n': out[w++] = ' '; p++; break;
                case 'r': p++; break;
                case 't': out[w++] = ' '; p++; break;
                case 'u': {
                    int h0 = p[1] ? hex_val(p[1]) : -1;
                    int h1 = p[2] ? hex_val(p[2]) : -1;
                    int h2 = p[3] ? hex_val(p[3]) : -1;
                    int h3 = p[4] ? hex_val(p[4]) : -1;
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        unsigned int cp = (unsigned int)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        w += encode_utf8(cp, out + w, out_sz - 1 - w);
                        p += 5;
                    } else {
                        p++;
                    }
                    break;
                }
                default:
                    out[w++] = *p++;
                    break;
            }
        } else {
            out[w++] = *p++;
        }
    }
    out[w] = '\0';
}

static void rounded_rect(cairo_t *cr, double x, double y, double w, double h, double r) {
    if (r > w / 2.0) r = w / 2.0;
    if (r > h / 2.0) r = h / 2.0;
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - r, y + r, r, -G_PI / 2.0, 0.0);
    cairo_arc(cr, x + w - r, y + h - r, r, 0.0, G_PI / 2.0);
    cairo_arc(cr, x + r, y + h - r, r, G_PI / 2.0, G_PI);
    cairo_arc(cr, x + r, y + r, r, G_PI, 3.0 * G_PI / 2.0);
    cairo_close_path(cr);
}

static const char *display_text_for(const OverlayApp *app, bool *is_placeholder) {
    if (strcmp(app->phase, "error") == 0) {
        *is_placeholder = false;
        return app->last_error[0] ? app->last_error : "Dictation error";
    }
    if (app->partial_text[0] != '\0') {
        *is_placeholder = false;
        size_t len = strlen(app->partial_text);
        // Keep the latest ~220 bytes visible on very long paragraphs.
        if (len > 220) {
            const char *cut = app->partial_text + (len - 220);
            // Advance to next UTF-8 character + word boundary.
            while (*cut && (((unsigned char)*cut & 0xC0) == 0x80)) cut++;
            const char *sp = strchr(cut, ' ');
            return sp ? sp + 1 : cut;
        }
        return app->partial_text;
    }
    *is_placeholder = true;
    if (strcmp(app->phase, "transcribing") == 0) {
        return "Transcribing on ANE…";
    }
    if (app->model_loading) {
        return "Listening (warming ANE)…";
    }
    return "Listening…";
}

static void update_window_size(OverlayApp *app) {
    bool is_placeholder = false;
    const char *txt = display_text_for(app, &is_placeholder);

    int target_w = 540;
    size_t len = strlen(txt);
    if (len < 28) {
        target_w = 360;
    } else if (len < 70) {
        target_w = 480;
    } else {
        target_w = 640;
    }

    int text_area_w = target_w - 170;
    if (text_area_w < 160) text_area_w = 160;

    PangoContext *pctx = gtk_widget_get_pango_context(app->canvas);
    PangoLayout *layout = pango_layout_new(pctx);
    PangoFontDescription *desc = pango_font_description_from_string("Sans 12");
    pango_layout_set_font_description(layout, desc);
    pango_layout_set_width(layout, text_area_w * PANGO_SCALE);
    pango_layout_set_wrap(layout, PANGO_WRAP_WORD_CHAR);
    pango_layout_set_text(layout, txt, -1);

    int pw = 0, ph = 0;
    pango_layout_get_pixel_size(layout, &pw, &ph);
    pango_font_description_free(desc);
    g_object_unref(layout);

    int target_h = ph + 28;
    if (target_h < 54) target_h = 54;
    if (target_h > 140) target_h = 140;

    if (target_w != app->cur_width || target_h != app->cur_height) {
        app->cur_width = target_w;
        app->cur_height = target_h;
        gtk_widget_set_size_request(app->canvas, target_w, target_h);
        gtk_window_resize(GTK_WINDOW(app->window), target_w, target_h);
    }
}

static gboolean on_draw(GtkWidget *widget, cairo_t *cr, gpointer user_data) {
    OverlayApp *app = (OverlayApp *)user_data;
    int w = gtk_widget_get_allocated_width(widget);
    int h = gtk_widget_get_allocated_height(widget);

    // Clear to transparent.
    cairo_set_operator(cr, CAIRO_OPERATOR_SOURCE);
    cairo_set_source_rgba(cr, 0, 0, 0, 0);
    cairo_paint(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_OVER);

    double pad = 2.0;
    double rw = w - 2.0 * pad;
    double rh = h - 2.0 * pad;

    // Accent color per phase.
    double ar = 0.94, ag = 0.27, ab = 0.27; // coral red for recording
    if (strcmp(app->phase, "transcribing") == 0) {
        ar = 0.96; ag = 0.62; ab = 0.04; // amber
    } else if (strcmp(app->phase, "recording") == 0 && app->model_loading) {
        ar = 0.16; ag = 0.76; ab = 0.87; // cyan while warming ANE
    }

    // Translucent dark pill background.
    rounded_rect(cr, pad, pad, rw, rh, 16.0);
    cairo_set_source_rgba(cr, 0.08, 0.09, 0.13, 0.92);
    cairo_fill_preserve(cr);

    // Glowing accent border.
    cairo_set_source_rgba(cr, ar, ag, ab, 0.85);
    cairo_set_line_width(cr, 1.8);
    cairo_stroke(cr);

    double cy = h / 2.0;

    // Status dot (pulses softly while recording).
    double pulse = 0.75 + 0.25 * sin(app->anim_tick * 0.22);
    cairo_arc(cr, 22.0, cy, 5.0, 0, 2.0 * G_PI);
    cairo_set_source_rgba(cr, ar, ag, ab, pulse);
    cairo_fill(cr);

    // 14-bar live waveform.
    double bar_x0 = 36.0;
    double bar_w = 3.0;
    double bar_gap = 2.5;
    double max_bar_h = 24.0;
    bool is_transcribing = (strcmp(app->phase, "transcribing") == 0);
    for (int i = 0; i < TRAIL_LEN; i++) {
        double v;
        if (is_transcribing) {
            v = 0.25 + 0.55 * (0.5 + 0.5 * sin(app->anim_tick * 0.35 - i * 0.55));
        } else {
            v = app->trail[i];
            if (v < 0.08) v = 0.08 + 0.04 * (0.5 + 0.5 * sin(app->anim_tick * 0.2 + i * 0.6));
        }
        double bh = 4.0 + v * (max_bar_h - 4.0);
        double bx = bar_x0 + i * (bar_w + bar_gap);
        rounded_rect(cr, bx, cy - bh / 2.0, bar_w, bh, 1.5);
        cairo_set_source_rgba(cr, ar, ag, ab, 0.35 + 0.65 * v);
        cairo_fill(cr);
    }

    // Timer label (m:ss).
    char timer_str[16];
    int secs = (int)app->elapsed_s;
    if (secs < 0) secs = 0;
    snprintf(timer_str, sizeof(timer_str), "%d:%02d", secs / 60, secs % 60);

    PangoLayout *tlay = pango_cairo_create_layout(cr);
    PangoFontDescription *tdesc = pango_font_description_from_string("Monospace 9.5");
    pango_layout_set_font_description(tlay, tdesc);
    pango_layout_set_text(tlay, timer_str, -1);
    int tw = 0, th = 0;
    pango_layout_get_pixel_size(tlay, &tw, &th);
    cairo_set_source_rgba(cr, 0.65, 0.70, 0.80, 0.95);
    cairo_move_to(cr, 118.0, cy - th / 2.0);
    pango_cairo_show_layout(cr, tlay);
    pango_font_description_free(tdesc);
    g_object_unref(tlay);

    // Vertical divider.
    cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 0.12);
    cairo_set_line_width(cr, 1.0);
    cairo_move_to(cr, 154.0, 14.0);
    cairo_line_to(cr, 154.0, h - 14.0);
    cairo_stroke(cr);

    // Live streaming transcript text.
    bool is_placeholder = false;
    const char *txt = display_text_for(app, &is_placeholder);

    PangoLayout *layout = pango_cairo_create_layout(cr);
    PangoFontDescription *desc = pango_font_description_from_string(is_placeholder ? "Sans Italic 11.5" : "Sans 12");
    pango_layout_set_font_description(layout, desc);
    int text_w = w - 180;
    if (text_w < 120) text_w = 120;
    pango_layout_set_width(layout, text_w * PANGO_SCALE);
    pango_layout_set_wrap(layout, PANGO_WRAP_WORD_CHAR);
    pango_layout_set_text(layout, txt, -1);

    int pw = 0, ph = 0;
    pango_layout_get_pixel_size(layout, &pw, &ph);
    if (is_placeholder) {
        cairo_set_source_rgba(cr, 0.62, 0.68, 0.78, 0.90);
    } else {
        cairo_set_source_rgba(cr, 0.95, 0.97, 1.0, 0.98);
    }
    cairo_move_to(cr, 166.0, cy - ph / 2.0);
    pango_cairo_show_layout(cr, layout);
    pango_font_description_free(desc);
    g_object_unref(layout);

    return FALSE;
}

static gboolean on_anim_tick(gpointer user_data) {
    OverlayApp *app = (OverlayApp *)user_data;
    if (!app->visible) {
        app->anim_timer_id = 0;
        return G_SOURCE_REMOVE;
    }
    app->anim_tick += 1.0;
    // Shift waveform trail and insert current level.
    for (int i = TRAIL_LEN - 1; i > 0; i--) {
        app->trail[i] = app->trail[i - 1];
    }
    app->trail[0] = app->audio_level;
    gtk_widget_queue_draw(app->canvas);
    return G_SOURCE_CONTINUE;
}

static void set_overlay_visible(OverlayApp *app, bool show) {
    if (show && !app->visible) {
        app->visible = true;
        memset(app->trail, 0, sizeof(app->trail));
        update_window_size(app);
        gtk_widget_show_all(app->window);
        // Make input click-through once realized.
        GdkWindow *gdk_win = gtk_widget_get_window(app->window);
        if (gdk_win) {
            cairo_region_t *empty = cairo_region_create();
            gdk_window_input_shape_combine_region(gdk_win, empty, 0, 0);
            cairo_region_destroy(empty);
        }
        if (app->anim_timer_id == 0) {
            app->anim_timer_id = g_timeout_add(33, on_anim_tick, app);
        }
    } else if (!show && app->visible) {
        app->visible = false;
        if (app->anim_timer_id != 0) {
            g_source_remove(app->anim_timer_id);
            app->anim_timer_id = 0;
        }
        gtk_widget_hide(app->window);
    }
}

static void handle_state_line(OverlayApp *app, const char *line) {
    parse_json_string(line, "phase", app->phase, sizeof(app->phase));
    parse_json_string(line, "partial_text", app->partial_text, sizeof(app->partial_text));
    parse_json_string(line, "last_error", app->last_error, sizeof(app->last_error));
    app->model_loaded = parse_json_bool(line, "model_loaded", false);
    app->model_loading = parse_json_bool(line, "model_loading", false);
    app->audio_level = parse_json_double(line, "audio_level", 0.0);
    app->elapsed_s = parse_json_double(line, "elapsed_s", 0.0);

    bool should_show = (strcmp(app->phase, "recording") == 0 ||
                        strcmp(app->phase, "transcribing") == 0 ||
                        strcmp(app->phase, "error") == 0);
    set_overlay_visible(app, should_show);
    if (should_show) {
        update_window_size(app);
        gtk_widget_queue_draw(app->canvas);
    }
}

static gboolean try_connect(gpointer user_data);

static void disconnect_socket(OverlayApp *app) {
    if (app->io_watch_id != 0) {
        g_source_remove(app->io_watch_id);
        app->io_watch_id = 0;
    }
    if (app->io_chan != NULL) {
        g_io_channel_unref(app->io_chan);
        app->io_chan = NULL;
    }
    if (app->sock_fd >= 0) {
        close(app->sock_fd);
        app->sock_fd = -1;
    }
    app->line_len = 0;
    set_overlay_visible(app, false);
    if (app->reconnect_timer_id == 0) {
        app->reconnect_timer_id = g_timeout_add(750, try_connect, app);
    }
}

static gboolean on_socket_readable(GIOChannel *src, GIOCondition cond, gpointer user_data) {
    (void)src;
    OverlayApp *app = (OverlayApp *)user_data;
    if (cond & (G_IO_HUP | G_IO_ERR | G_IO_NVAL)) {
        disconnect_socket(app);
        return G_SOURCE_REMOVE;
    }

    char buf[2048];
    for (;;) {
        ssize_t n = read(app->sock_fd, buf, sizeof(buf));
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++) {
                char c = buf[i];
                if (c == '\n') {
                    app->line_buf[app->line_len] = '\0';
                    if (app->line_len > 0) {
                        handle_state_line(app, app->line_buf);
                    }
                    app->line_len = 0;
                } else if (app->line_len + 1 < LINE_BUF_LEN) {
                    app->line_buf[app->line_len++] = c;
                }
            }
        } else if (n == 0) {
            disconnect_socket(app);
            return G_SOURCE_REMOVE;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                break;
            }
            disconnect_socket(app);
            return G_SOURCE_REMOVE;
        }
    }
    return G_SOURCE_CONTINUE;
}

static gboolean try_connect(gpointer user_data) {
    OverlayApp *app = (OverlayApp *)user_data;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return G_SOURCE_CONTINUE;

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, app->sock_path, sizeof(addr.sun_path) - 1);

    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return G_SOURCE_CONTINUE;
    }

    const char *req = "{\"action\":\"watch\",\"waybar\":false}\n";
    if (write(fd, req, strlen(req)) < 0) {
        close(fd);
        return G_SOURCE_CONTINUE;
    }

    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);

    app->sock_fd = fd;
    app->io_chan = g_io_channel_unix_new(fd);
    app->io_watch_id = g_io_add_watch(app->io_chan, G_IO_IN | G_IO_HUP | G_IO_ERR, on_socket_readable, app);
    app->reconnect_timer_id = 0;
    return G_SOURCE_REMOVE;
}

int main(int argc, char **argv) {
    gtk_init(&argc, &argv);

    OverlayApp app;
    memset(&app, 0, sizeof(app));
    app.sock_fd = -1;
    default_socket_path(app.sock_path, sizeof(app.sock_path));
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--socket") == 0) {
            snprintf(app.sock_path, sizeof(app.sock_path), "%s", argv[i + 1]);
        }
    }

    app.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_decorated(GTK_WINDOW(app.window), FALSE);
    gtk_widget_set_app_paintable(app.window, TRUE);

    GdkScreen *screen = gtk_widget_get_screen(app.window);
    GdkVisual *visual = gdk_screen_get_rgba_visual(screen);
    if (visual) {
        gtk_widget_set_visual(app.window, visual);
    }

    gtk_layer_init_for_window(GTK_WINDOW(app.window));
    gtk_layer_set_layer(GTK_WINDOW(app.window), GTK_LAYER_SHELL_LAYER_OVERLAY);
    gtk_layer_set_namespace(GTK_WINDOW(app.window), "vane-dictate-overlay");
    gtk_layer_set_anchor(GTK_WINDOW(app.window), GTK_LAYER_SHELL_EDGE_BOTTOM, TRUE);
    gtk_layer_set_margin(GTK_WINDOW(app.window), GTK_LAYER_SHELL_EDGE_BOTTOM, 36);
    gtk_layer_set_keyboard_mode(GTK_WINDOW(app.window), GTK_LAYER_SHELL_KEYBOARD_MODE_NONE);
    gtk_layer_set_exclusive_zone(GTK_WINDOW(app.window), -1);

    app.canvas = gtk_drawing_area_new();
    app.cur_width = 360;
    app.cur_height = 54;
    gtk_widget_set_size_request(app.canvas, app.cur_width, app.cur_height);
    g_signal_connect(app.canvas, "draw", G_CALLBACK(on_draw), &app);
    gtk_container_add(GTK_CONTAINER(app.window), app.canvas);

    if (try_connect(&app) == G_SOURCE_CONTINUE) {
        app.reconnect_timer_id = g_timeout_add(750, try_connect, &app);
    }

    gtk_main();
    return 0;
}
