// llmtree — a `tree`-like CLI that summarizes every file with an LLM.
//
// Walks a directory and prints the tree immediately, with a braille spinner
// after each filename. Workers call the Anthropic (Haiku) API in parallel; as
// each summary arrives it is drawn on the line(s) below its filename, indented
// to align with the filename and carrying the tree's vertical bars so the tree
// structure is never broken. The on-screen block is repainted in place, with
// exact physical-row counts so the cursor math stays correct.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdarg.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <locale.h>
#include <wchar.h>

#include <curl/curl.h>
#include "summarize.h"

// ----------------------------------------------------------
// Config
// ----------------------------------------------------------

#define DEFAULT_JOBS 8
#define HEAD_CAP (8 * 1024)         // max bytes of file head to send
#define CONTENT_SIZE (HEAD_CAP + 1024)
#define BINARY_SCAN 4096            // bytes scanned for a NUL to flag binary
#define SUMMARY_MAX 2048            // per-node summary buffer
#define FRAME_DELAY_MS 80           // spinner animation period

// ANSI codes (used only when stdout is a TTY).
#define DIM   "\x1b[2m"
#define RED   "\x1b[31m"
#define CYAN  "\x1b[36m"
#define RESET "\x1b[0m"

// Branch connectors are 4 display columns wide each; the summary indent matches.
#define BRANCH_MID  "├── "
#define BRANCH_LAST "└── "
#define CONT_BAR    "│   "
#define CONT_BLANK  "    "

static const char *SPIN[] = {
    "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"
};
#define SPIN_N 10

static bool g_color = false;
static volatile sig_atomic_t g_cursor_hidden = 0;
static int g_spin = 0;  // braille spinner frame, advanced while awaiting a file

typedef struct Node {
    char *name;                 // entry name (basename)
    char *path;                 // full path for I/O
    char *rel;                  // path relative to root (sent to the model)
    bool is_dir;
    struct Node **children;
    int n_children;
    char summary[SUMMARY_MAX];  // filled by worker (files only)
    bool failed;                // summary holds an error message
    bool done;                  // set true once the file has been processed
} Node;

typedef struct {
    const char *root;
    int max_depth;              // -1 = unlimited
    int jobs;
    bool all;                   // include dotfiles
    int words;                  // max words per summary
    const char *model;
    const char *api_key;
} Config;

// ----------------------------------------------------------
// Small utilities
// ----------------------------------------------------------

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
    return p;
}

static char *xstrdup(const char *s) {
    char *p = strdup(s);
    if (!p) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
    return p;
}

// printf into a freshly malloc'd string.
static char *aprintf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) return xstrdup("");
    char *s = xmalloc((size_t)n + 1);
    va_start(ap, fmt);
    vsnprintf(s, (size_t)n + 1, fmt, ap);
    va_end(ap);
    return s;
}

// ----------------------------------------------------------
// UTF-8 display width (so wrapping and cursor math are column-accurate)
// ----------------------------------------------------------

// Width of the first `len` bytes of `s`, in terminal columns.
static int disp_width_n(const char *s, size_t len) {
    mbstate_t ps;
    memset(&ps, 0, sizeof(ps));
    int total = 0;
    size_t i = 0;
    while (i < len) {
        wchar_t wc;
        size_t n = mbrtowc(&wc, s + i, len - i, &ps);
        if (n == (size_t)-1 || n == (size_t)-2) {  // invalid byte
            memset(&ps, 0, sizeof(ps));
            total += 1;
            i += 1;
            continue;
        }
        if (n == 0) n = 1;  // embedded NUL
        int w = wcwidth(wc);
        total += (w < 0) ? 1 : w;
        i += n;
    }
    return total;
}

static int disp_width(const char *s) { return disp_width_n(s, strlen(s)); }

// ----------------------------------------------------------
// Word wrap by display columns. Returns malloc'd array of malloc'd segments.
// ----------------------------------------------------------

static void seg_push(char ***segs, int *n, int *cap, char *s) {
    if (*n == *cap) {
        *cap = *cap ? *cap * 2 : 8;
        *segs = realloc(*segs, (size_t)*cap * sizeof(char *));
        if (!*segs) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
    }
    (*segs)[(*n)++] = s;
}

// Break a word with no spaces into chunks each <= budget columns.
static void hard_break(const char *w, size_t wlen, int budget,
                       char ***segs, int *n, int *cap) {
    mbstate_t ps;
    memset(&ps, 0, sizeof(ps));
    size_t start = 0, i = 0;
    int curw = 0;
    while (i < wlen) {
        wchar_t wc;
        size_t adv = mbrtowc(&wc, w + i, wlen - i, &ps);
        if (adv == (size_t)-1 || adv == (size_t)-2) { memset(&ps, 0, sizeof(ps)); adv = 1; }
        if (adv == 0) adv = 1;
        int cw = wcwidth(wc);
        if (cw < 0) cw = 1;
        if (curw + cw > budget && curw > 0) {
            char *chunk = xmalloc(i - start + 1);
            memcpy(chunk, w + start, i - start);
            chunk[i - start] = '\0';
            seg_push(segs, n, cap, chunk);
            start = i;
            curw = 0;
        }
        curw += cw;
        i += adv;
    }
    if (i > start) {
        char *chunk = xmalloc(i - start + 1);
        memcpy(chunk, w + start, i - start);
        chunk[i - start] = '\0';
        seg_push(segs, n, cap, chunk);
    }
}

// Word-wrap `text` to `budget` columns. Always returns at least one segment.
static char **wrap_text(const char *text, int budget, int *out_n) {
    if (budget < 1) budget = 1;
    char **segs = NULL;
    int n = 0, cap = 0;
    char *cur = xmalloc(strlen(text) + 2);
    size_t curlen = 0;
    int curw = 0;

    const char *p = text;
    while (*p) {
        while (*p == ' ') p++;          // skip spaces between words
        if (!*p) break;
        const char *ws = p;
        while (*p && *p != ' ') p++;
        size_t wbytes = (size_t)(p - ws);
        int wword = disp_width_n(ws, wbytes);

        if (wword > budget) {            // word longer than a whole line
            if (curw > 0) {
                seg_push(&segs, &n, &cap, xstrdup(cur));
                curlen = 0; cur[0] = '\0'; curw = 0;
            }
            hard_break(ws, wbytes, budget, &segs, &n, &cap);
            continue;
        }
        if (curw == 0) {
            memcpy(cur, ws, wbytes); curlen = wbytes; cur[curlen] = '\0'; curw = wword;
        } else if (curw + 1 + wword <= budget) {
            cur[curlen++] = ' ';
            memcpy(cur + curlen, ws, wbytes); curlen += wbytes; cur[curlen] = '\0';
            curw += 1 + wword;
        } else {
            seg_push(&segs, &n, &cap, xstrdup(cur));
            memcpy(cur, ws, wbytes); curlen = wbytes; cur[curlen] = '\0'; curw = wword;
        }
    }
    if (curw > 0) seg_push(&segs, &n, &cap, xstrdup(cur));
    if (n == 0) seg_push(&segs, &n, &cap, xstrdup(""));
    free(cur);
    *out_n = n;
    return segs;
}

// ----------------------------------------------------------
// Directory walk -> tree of Nodes
// ----------------------------------------------------------

static char *join_path(const char *dir, const char *name) {
    if (strcmp(dir, ".") == 0) return xstrdup(name);
    size_t dl = strlen(dir);
    if (dl > 0 && dir[dl - 1] == '/') return aprintf("%s%s", dir, name);
    return aprintf("%s/%s", dir, name);
}

static int cmp_nodes(const void *a, const void *b) {
    const Node *na = *(const Node *const *)a;
    const Node *nb = *(const Node *const *)b;
    return strcmp(na->name, nb->name);
}

static Node *build_tree(const Config *cfg, const char *path, const char *name,
                        const char *rel, int depth_left) {
    struct stat st;
    if (lstat(path, &st) != 0) return NULL;

    Node *node = xmalloc(sizeof(Node));
    memset(node, 0, sizeof(Node));
    node->name = xstrdup(name);
    node->path = xstrdup(path);
    node->rel = xstrdup(rel);
    node->is_dir = S_ISDIR(st.st_mode);

    if (!node->is_dir) return node;
    if (depth_left == 0) return node;  // at the limit: keep dir, don't descend

    DIR *d = opendir(path);
    if (!d) return node;  // unreadable dir — show it empty

    Node **kids = NULL;
    int cap = 0, n = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
        if (!cfg->all && de->d_name[0] == '.') continue;

        char *child_path = join_path(path, de->d_name);
        char *child_rel = join_path(rel, de->d_name);
        Node *child = build_tree(cfg, child_path, de->d_name, child_rel,
                                 depth_left < 0 ? -1 : depth_left - 1);
        free(child_path);
        free(child_rel);
        if (!child) continue;

        if (n == cap) {
            cap = cap ? cap * 2 : 16;
            kids = realloc(kids, (size_t)cap * sizeof(Node *));
            if (!kids) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
        }
        kids[n++] = child;
    }
    closedir(d);

    if (n > 0) qsort(kids, (size_t)n, sizeof(Node *), cmp_nodes);
    node->children = kids;
    node->n_children = n;
    return node;
}

static void free_tree(Node *node) {
    if (!node) return;
    for (int i = 0; i < node->n_children; i++) free_tree(node->children[i]);
    free(node->children);
    free(node->name);
    free(node->path);
    free(node->rel);
    free(node);
}

// ----------------------------------------------------------
// Collect file nodes into a flat task array
// ----------------------------------------------------------

typedef struct { Node **items; int n; int cap; } TaskList;

static void task_push(TaskList *tl, Node *node) {
    if (tl->n == tl->cap) {
        tl->cap = tl->cap ? tl->cap * 2 : 64;
        tl->items = realloc(tl->items, (size_t)tl->cap * sizeof(Node *));
        if (!tl->items) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
    }
    tl->items[tl->n++] = node;
}

static void collect_files(Node *node, TaskList *tl) {
    if (!node->is_dir) { task_push(tl, node); return; }
    for (int i = 0; i < node->n_children; i++) collect_files(node->children[i], tl);
}

// ----------------------------------------------------------
// Per-file work: read head, build prompt, call the model
// ----------------------------------------------------------

// Returns true if an API call is needed (content filled). Returns false if the
// file should be labeled without a call: skip_msg gets the label, *skip_fail set.
static bool build_file_prompt(Node *node, char *content, size_t content_size,
                              char *skip_msg, size_t skip_size, bool *skip_fail) {
    *skip_fail = false;
    struct stat st;
    if (stat(node->path, &st) != 0) {
        snprintf(skip_msg, skip_size, "(unreadable)");
        *skip_fail = true;
        return false;
    }
    if (st.st_size == 0) {
        snprintf(skip_msg, skip_size, "(empty file)");
        return false;
    }

    FILE *f = fopen(node->path, "rb");
    if (!f) {
        snprintf(skip_msg, skip_size, "(unreadable)");
        *skip_fail = true;
        return false;
    }

    // Read up to ~1/3 of the file, capped at HEAD_CAP.
    size_t want = (size_t)st.st_size / 3;
    if (want < 256) want = (size_t)st.st_size;  // tiny files: send all of it
    if (want > HEAD_CAP) want = HEAD_CAP;

    char *buf = malloc(want + 1);
    if (!buf) {
        fclose(f);
        snprintf(skip_msg, skip_size, "(out of memory)");
        *skip_fail = true;
        return false;
    }
    size_t got = fread(buf, 1, want, f);
    fclose(f);
    buf[got] = '\0';

    bool binary = false;
    size_t scan = got < BINARY_SCAN ? got : BINARY_SCAN;
    for (size_t i = 0; i < scan; i++) {
        if (buf[i] == '\0') { binary = true; break; }
    }

    if (binary) {
        snprintf(content, content_size,
                 "Filename: %s\n(binary file, %lld bytes - contents omitted)",
                 node->rel, (long long)st.st_size);
    } else {
        snprintf(content, content_size, "Filename: %s\n\n%s", node->rel, buf);
    }
    free(buf);
    return true;
}

// Shared state between the worker pool and the render thread.
typedef struct {
    const Config *cfg;
    TaskList *tasks;
    pthread_mutex_t task_mx;    // guards `next`
    int next;
    pthread_mutex_t state_mx;   // guards node->done/summary/failed and `completed`
    int completed;
} Shared;

static void *worker(void *arg) {
    Shared *sh = (Shared *)arg;
    char *content = xmalloc(CONTENT_SIZE);

    for (;;) {
        pthread_mutex_lock(&sh->task_mx);
        int idx = sh->next < sh->tasks->n ? sh->next++ : -1;
        pthread_mutex_unlock(&sh->task_mx);
        if (idx < 0) break;

        Node *node = sh->tasks->items[idx];
        char skip[64];
        bool skip_fail = false;
        bool need_api = build_file_prompt(node, content, CONTENT_SIZE,
                                          skip, sizeof(skip), &skip_fail);
        if (!need_api) {
            pthread_mutex_lock(&sh->state_mx);
            snprintf(node->summary, sizeof(node->summary), "%s", skip);
            node->failed = skip_fail;
            node->done = true;
            sh->completed++;
            pthread_mutex_unlock(&sh->state_mx);
            continue;
        }

        char result[SUMMARY_MAX];
        bool ok = summarize(sh->cfg->api_key, sh->cfg->model, content,
                            sh->cfg->words, result, sizeof(result));
        pthread_mutex_lock(&sh->state_mx);
        if (ok) {
            snprintf(node->summary, sizeof(node->summary), "%s", result);
        } else {
            snprintf(node->summary, sizeof(node->summary), "[error: %s]", result);
            node->failed = true;
        }
        node->done = true;
        sh->completed++;
        pthread_mutex_unlock(&sh->state_mx);
    }

    free(content);
    return NULL;
}

// ----------------------------------------------------------
// Frame rendering: tree -> list of terminal lines (each fits one logical line)
// ----------------------------------------------------------

typedef struct { char *s; int visw; } Line;     // s may contain color codes; visw excludes them
typedef struct { Line *items; int n, cap; } Lines;

static void lines_init(Lines *L) { L->items = NULL; L->n = 0; L->cap = 0; }

static void lines_push(Lines *L, char *s, int visw) {
    if (L->n == L->cap) {
        L->cap = L->cap ? L->cap * 2 : 64;
        L->items = realloc(L->items, (size_t)L->cap * sizeof(Line));
        if (!L->items) { fprintf(stderr, "llmtree: out of memory\n"); exit(1); }
    }
    L->items[L->n].s = s;
    L->items[L->n].visw = visw;
    L->n++;
}

static void lines_free(Lines *L) {
    for (int i = 0; i < L->n; i++) free(L->items[i].s);
    free(L->items);
    L->items = NULL; L->n = 0; L->cap = 0;
}

// Render a file's name line (+ summary continuation lines) into `L`.
// `branch` is the connector before the name; `cont` is the indent prefix for the
// summary, which aligns the summary text under the filename.
static void render_file(const Node *node, const char *prefix, const char *branch,
                        const char *cont, int spin, Lines *L, int W) {
    int base_w = disp_width(prefix) + disp_width(branch) + disp_width(node->name);

    if (!node->done) {
        // Pending file: name + animated braille spinner.
        const char *g = SPIN[spin % SPIN_N];
        char *s = g_color
            ? aprintf("%s%s%s " CYAN "%s" RESET, prefix, branch, node->name, g)
            : aprintf("%s%s%s %s", prefix, branch, node->name, g);
        lines_push(L, s, base_w + 2);  // " " + glyph (1 col)
    } else {
        lines_push(L, aprintf("%s%s%s", prefix, branch, node->name), base_w);
    }

    if (node->done && node->summary[0]) {
        int contw = disp_width(cont);
        int budget = W - contw;
        if (budget < 8) budget = 8;

        int nseg = 0;
        char **segs = wrap_text(node->summary, budget, &nseg);
        const char *color = node->failed ? RED : DIM;
        for (int i = 0; i < nseg; i++) {
            int vw = contw + disp_width(segs[i]);
            char *s = g_color
                ? aprintf("%s%s%s" RESET, cont, color, segs[i])
                : aprintf("%s%s", cont, segs[i]);
            lines_push(L, s, vw);
            free(segs[i]);
        }
        free(segs);
    }
}

// Render one node (and its subtree) into `L`. Caller holds state_mx.
// `prefix` is the accumulated ancestor indent; `W` is the terminal width.
static void render_node(const Node *node, const char *prefix, bool is_last,
                        bool is_root, int spin, Lines *L, int W) {
    if (is_root) {
        if (!node->is_dir) {
            // A single file given directly as the target: no branch, indent 0.
            render_file(node, "", "", "", spin, L, W);
            return;
        }
        lines_push(L, xstrdup(node->name), disp_width(node->name));
    } else {
        const char *branch = is_last ? BRANCH_LAST : BRANCH_MID;
        if (!node->is_dir) {
            char *cont = aprintf("%s%s", prefix, is_last ? CONT_BLANK : CONT_BAR);
            render_file(node, prefix, branch, cont, spin, L, W);
            free(cont);
        } else {
            int base_w = disp_width(prefix) + disp_width(branch) + disp_width(node->name);
            lines_push(L, aprintf("%s%s%s", prefix, branch, node->name), base_w);
        }
    }

    if (!node->is_dir || node->n_children == 0) return;

    char child_prefix[4096];
    if (is_root)
        child_prefix[0] = '\0';
    else
        snprintf(child_prefix, sizeof(child_prefix), "%s%s", prefix,
                 is_last ? CONT_BLANK : CONT_BAR);

    for (int i = 0; i < node->n_children; i++)
        render_node(node->children[i], child_prefix, i == node->n_children - 1,
                    false, spin, L, W);
}

static void build_frame(const Node *root, Shared *sh, int spin, Lines *L, int W) {
    pthread_mutex_lock(&sh->state_mx);
    render_node(root, "", true, true, spin, L, W);
    pthread_mutex_unlock(&sh->state_mx);
}

static int ceil_rows(int visw, int W) {
    if (visw < 1) visw = 1;
    if (W < 1) W = 1;
    return (visw + W - 1) / W;
}

static int print_frame(const Lines *L, int W) {
    int r = 0;
    for (int i = 0; i < L->n; i++) {
        fputs(L->items[i].s, stdout);
        fputc('\n', stdout);
        r += ceil_rows(L->items[i].visw, W);
    }
    fflush(stdout);
    return r;
}

// ----------------------------------------------------------
// Terminal helpers
// ----------------------------------------------------------

static void term_size(int *w, int *h) {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        *w = ws.ws_col;
        *h = ws.ws_row > 0 ? ws.ws_row : 24;
        return;
    }
    const char *c = getenv("COLUMNS");
    *w = c ? atoi(c) : 80; if (*w <= 0) *w = 80;
    const char *l = getenv("LINES");
    *h = l ? atoi(l) : 24;  if (*h <= 0) *h = 24;
}

static void handle_sig(int sig) {
    // Restore the cursor before dying.
    if (g_cursor_hidden) {
        ssize_t r = write(STDOUT_FILENO, "\x1b[?25h", 6);
        (void)r;
    }
    _exit(128 + sig);
}

static void sleep_ms(int ms) {
    struct timespec ts = { .tv_sec = ms / 1000, .tv_nsec = (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

// ----------------------------------------------------------
// Streaming renderer (interactive)
//
// Print the tree top-to-bottom in the normal buffer so the terminal stays
// scrollable during the run. Workers prefetch summaries in parallel; the printer
// walks the tree in display order and commits each line permanently. Only the
// bottom line is volatile — a spinner for the file currently being awaited,
// redrawn with a carriage return (never a vertical cursor move), so committed
// lines above are untouched and scrollback/wheel-scroll work normally.
// ----------------------------------------------------------

// Block until `node` is summarized, animating a spinner on the bottom line.
static void wait_for_file(const Node *node, const char *prefix,
                          const char *branch, Shared *sh) {
    for (;;) {
        pthread_mutex_lock(&sh->state_mx);
        bool d = node->done;
        pthread_mutex_unlock(&sh->state_mx);
        if (d) return;

        const char *g = SPIN[g_spin % SPIN_N];
        if (g_color)
            printf("\r%s%s%s " CYAN "%s" RESET "\x1b[K", prefix, branch, node->name, g);
        else
            printf("\r%s%s%s %s\x1b[K", prefix, branch, node->name, g);
        fflush(stdout);
        sleep_ms(FRAME_DELAY_MS);
        g_spin = (g_spin + 1) % SPIN_N;
    }
}

// Overwrite the spinner line (if any) with the final filename, then the summary.
static void commit_file(const Node *node, const char *prefix, const char *branch,
                        const char *cont, int W) {
    printf("\r%s%s%s\x1b[K\n", prefix, branch, node->name);
    if (!node->summary[0]) return;

    int contw = disp_width(cont);
    int budget = W - contw;
    if (budget < 8) budget = 8;
    int nseg = 0;
    char **segs = wrap_text(node->summary, budget, &nseg);
    const char *color = node->failed ? RED : DIM;
    for (int i = 0; i < nseg; i++) {
        if (g_color) printf("%s%s%s" RESET "\n", cont, color, segs[i]);
        else         printf("%s%s\n", cont, segs[i]);
        free(segs[i]);
    }
    free(segs);
}

static void stream_node(const Node *node, const char *prefix, bool is_last,
                        bool is_root, Shared *sh, int W) {
    if (is_root && !node->is_dir) {
        // A single file given directly as the target.
        wait_for_file(node, "", "", sh);
        commit_file(node, "", "", "", W);
        return;
    }
    if (is_root) {
        printf("%s\n", node->name);
    } else {
        const char *branch = is_last ? BRANCH_LAST : BRANCH_MID;
        if (node->is_dir) {
            printf("%s%s%s\n", prefix, branch, node->name);
        } else {
            char *cont = aprintf("%s%s", prefix, is_last ? CONT_BLANK : CONT_BAR);
            wait_for_file(node, prefix, branch, sh);
            commit_file(node, prefix, branch, cont, W);
            free(cont);
        }
    }

    if (!node->is_dir || node->n_children == 0) return;

    char child_prefix[4096];
    if (is_root)
        child_prefix[0] = '\0';
    else
        snprintf(child_prefix, sizeof(child_prefix), "%s%s", prefix,
                 is_last ? CONT_BLANK : CONT_BAR);

    for (int i = 0; i < node->n_children; i++)
        stream_node(node->children[i], child_prefix, i == node->n_children - 1,
                    false, sh, W);
}

// ----------------------------------------------------------
// Driver
// ----------------------------------------------------------

static void run(const Config *cfg, Node *root, TaskList *tasks) {
    int W, H;
    term_size(&W, &H);
    (void)H;

    Shared sh = { .cfg = cfg, .tasks = tasks, .next = 0, .completed = 0 };
    pthread_mutex_init(&sh.task_mx, NULL);
    pthread_mutex_init(&sh.state_mx, NULL);

    int nthreads = 0;
    pthread_t *threads = NULL;
    if (tasks->n > 0) {
        nthreads = cfg->jobs;
        if (nthreads > tasks->n) nthreads = tasks->n;
        if (nthreads < 1) nthreads = 1;
        threads = xmalloc((size_t)nthreads * sizeof(pthread_t));
        for (int i = 0; i < nthreads; i++)
            pthread_create(&threads[i], NULL, worker, &sh);
    }
    bool joined = false;
    #define JOIN_ALL() do { if (!joined) { for (int i = 0; i < nthreads; i++) \
        pthread_join(threads[i], NULL); joined = true; } } while (0)

    if (!g_color || tasks->n == 0) {
        // Non-interactive (piped/redirected), or nothing to summarize: wait,
        // then print the final tree once.
        if (nthreads > 0) {
            fprintf(stderr, "llmtree: summarizing %d file(s) with %s (j=%d)...\n",
                    tasks->n, cfg->model, cfg->jobs);
            JOIN_ALL();
        }
        Lines f;
        lines_init(&f);
        build_frame(root, &sh, 0, &f, W);
        print_frame(&f, W);
        lines_free(&f);
    } else {
        // Interactive: stream the tree top-to-bottom in the normal buffer so the
        // terminal stays scrollable during the run. Only the bottom line (the
        // spinner for the file currently being awaited) is volatile.
        signal(SIGINT, handle_sig);
        signal(SIGTERM, handle_sig);
        fputs("\x1b[?25l", stdout);  // hide cursor during animation
        g_cursor_hidden = 1;

        stream_node(root, "", true, true, &sh, W);

        fputs("\x1b[?25h", stdout);  // show cursor
        fflush(stdout);
        g_cursor_hidden = 0;
    }

    JOIN_ALL();
    free(threads);
    pthread_mutex_destroy(&sh.task_mx);
    pthread_mutex_destroy(&sh.state_mx);
    #undef JOIN_ALL
}

// ----------------------------------------------------------
// CLI
// ----------------------------------------------------------

static void usage(const char *prog) {
    fprintf(stderr,
        "usage: %s [PATH] [-L depth] [-j jobs] [-s words] [-a] [-m model]\n"
        "  PATH       directory or file to summarize (default: .)\n"
        "  -L depth   max depth, like tree -L (default: unlimited)\n"
        "  -j jobs    concurrent API requests (default: %d)\n"
        "  -s words   max words per summary (default: %d)\n"
        "  -a         include dotfiles (default: hidden)\n"
        "  -m model   model id (default: %s)\n",
        prog, DEFAULT_JOBS, LLMTREE_DEFAULT_WORDS, LLMTREE_DEFAULT_MODEL);
}

int main(int argc, char **argv) {
    setlocale(LC_ALL, "");  // enable wcwidth/mbrtowc for UTF-8 width

    Config cfg = {
        .root = ".",
        .max_depth = -1,
        .jobs = DEFAULT_JOBS,
        .all = false,
        .words = LLMTREE_DEFAULT_WORDS,
        .model = LLMTREE_DEFAULT_MODEL,
        .api_key = NULL,
    };
    bool have_path = false;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-L") == 0 && i + 1 < argc) {
            cfg.max_depth = atoi(argv[++i]);
        } else if (strcmp(a, "-j") == 0 && i + 1 < argc) {
            cfg.jobs = atoi(argv[++i]);
        } else if (strcmp(a, "-s") == 0 && i + 1 < argc) {
            cfg.words = atoi(argv[++i]);
            if (cfg.words < 1) cfg.words = 1;
        } else if (strcmp(a, "-m") == 0 && i + 1 < argc) {
            cfg.model = argv[++i];
        } else if (strcmp(a, "-a") == 0) {
            cfg.all = true;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (a[0] == '-') {
            fprintf(stderr, "llmtree: unknown option '%s'\n", a);
            usage(argv[0]);
            return 2;
        } else if (!have_path) {
            cfg.root = a;
            have_path = true;
        } else {
            fprintf(stderr, "llmtree: unexpected argument '%s'\n", a);
            return 2;
        }
    }

    cfg.api_key = getenv("ANTHROPIC_API_KEY");
    if (!cfg.api_key || cfg.api_key[0] == '\0') {
        fprintf(stderr, "llmtree: ANTHROPIC_API_KEY is not set\n");
        return 1;
    }

    struct stat st;
    if (stat(cfg.root, &st) != 0) {
        fprintf(stderr, "llmtree: cannot access '%s': %s\n", cfg.root, strerror(errno));
        return 1;
    }

    g_color = isatty(STDOUT_FILENO);
    curl_global_init(CURL_GLOBAL_DEFAULT);

    Node *root = build_tree(&cfg, cfg.root, cfg.root, cfg.root, cfg.max_depth);
    if (!root) {
        fprintf(stderr, "llmtree: failed to read '%s'\n", cfg.root);
        curl_global_cleanup();
        return 1;
    }

    TaskList tasks = {0};
    collect_files(root, &tasks);

    run(&cfg, root, &tasks);

    free(tasks.items);
    free_tree(root);
    curl_global_cleanup();
    return 0;
}
