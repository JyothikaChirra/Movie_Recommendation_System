/*
 * ============================================================
 *   Parallel Movie Recommendation System using OpenMP
 *   High Performance Computing (HPC) Project
 * ============================================================
 *
 *  User Input  : Genre, Language, Year
 *  Output      : Matching movies sorted by rating
 *  Parallelism : OpenMP (#pragma omp parallel for)
 *
 *  Compile:
 *    gcc -fopenmp movie_recommender.c -o movie_recommender
 *
 *  Run:
 *    ./movie_recommender
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <omp.h>

/* ─── Constants ─────────────────────────────────────────── */
#define MAX_MOVIES     40000
#define MAX_TITLE      100
#define MAX_GENRE      60
#define MAX_LANG       30
#define MAX_LINE       300
#define TOP_N          10
#define NUM_THREADS    4

/* ─── Movie Struct ───────────────────────────────────────── */
typedef struct {
    int   movieId;
    char  title[MAX_TITLE];
    char  genre[MAX_GENRE];
    char  language[MAX_LANG];
    int   year;
    float rating;
} Movie;

/* ─── Globals ────────────────────────────────────────────── */
Movie dataset[MAX_MOVIES];   /* Full dataset loaded into shared memory */
int   total_movies = 0;

/* ─── Utility ────────────────────────────────────────────── */

void to_lower(char *s) {
    for (; *s; s++) *s = (char)tolower((unsigned char)*s);
}

void trim(char *s) {
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    int n = (int)strlen(s);
    while (n > 0 && isspace((unsigned char)s[n-1])) s[--n] = '\0';
}

/* Case-insensitive substring match */
int contains(const char *text, const char *word) {
    char t[MAX_TITLE], w[MAX_GENRE];
    strncpy(t, text, sizeof(t)-1); t[sizeof(t)-1] = '\0';
    strncpy(w, word, sizeof(w)-1); w[sizeof(w)-1] = '\0';
    to_lower(t);
    to_lower(w);
    return strstr(t, w) != NULL;
}

/* ─── CSV Parser ─────────────────────────────────────────── */

int split_csv(char *line, char fields[][MAX_TITLE], int max_f) {
    int fi = 0, ci = 0, in_q = 0;
    for (int i = 0; line[i] && fi < max_f; i++) {
        char c = line[i];
        if (c == '"') { in_q = !in_q; continue; }
        if (c == ',' && !in_q) {
            fields[fi][ci] = '\0'; trim(fields[fi]); fi++; ci = 0;
        } else if (c != '\n' && c != '\r') {
            if (ci < MAX_TITLE - 1) fields[fi][ci++] = c;
        }
    }
    fields[fi][ci] = '\0'; trim(fields[fi]); fi++;
    return fi;
}

/* ─── Load Dataset ───────────────────────────────────────── */

int load_movies(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        printf("\n  [ERROR] Cannot open '%s'\n", filename);
        printf("  >> Make sure movies.csv is in the SAME folder as this .exe\n\n");
        return -1;
    }

    char line[MAX_LINE];
    char fields[8][MAX_TITLE];
    int  line_no = 0;

    while (fgets(line, sizeof(line), fp) && total_movies < MAX_MOVIES) {
        line_no++;
        if (line_no == 1) continue;   /* skip header row */

        if (split_csv(line, fields, 8) < 6) continue;

        int   id     = atoi(fields[0]);
        int   year   = atoi(fields[4]);
        float rating = (float)atof(fields[5]);

        if (id <= 0 || year < 1900) continue;

        Movie *m = &dataset[total_movies];
        m->movieId = id;
        m->year    = year;
        m->rating  = rating;
        strncpy(m->title,    fields[1], MAX_TITLE-1); m->title[MAX_TITLE-1]   = '\0';
        strncpy(m->genre,    fields[2], MAX_GENRE-1); m->genre[MAX_GENRE-1]   = '\0';
        strncpy(m->language, fields[3], MAX_LANG-1);  m->language[MAX_LANG-1] = '\0';

        total_movies++;
    }

    fclose(fp);
    return total_movies;
}

/* ─── Serial Filter ──────────────────────────────────────── */

int filter_serial(const char *genre, const char *lang, int year,
                  Movie *out, int max_out) {
    int count = 0;
    for (int i = 0; i < total_movies; i++) {
        Movie *m = &dataset[i];
        if (strlen(genre) > 0 && !contains(m->genre,    genre)) continue;
        if (strlen(lang)  > 0 && !contains(m->language, lang))  continue;
        if (year > 0           && m->year != year)               continue;
        if (count < max_out) out[count++] = *m;
    }
    return count;
}

/* ─── Parallel Filter (OpenMP) ───────────────────────────── */

int filter_parallel(const char *genre, const char *lang, int year,
                    Movie *out, int max_out) {
    int shared_count = 0;

    omp_set_num_threads(NUM_THREADS);

    #pragma omp parallel shared(out, shared_count)
    {
        /* Private buffer per thread — avoids locking on every match */
        Movie *local = (Movie *)malloc(max_out * sizeof(Movie));
        int    lcnt  = 0;

        if (local) {
            /* Each thread processes its chunk of the dataset */
            #pragma omp for schedule(dynamic, 128) nowait
            for (int i = 0; i < total_movies; i++) {
                Movie *m = &dataset[i];
                if (strlen(genre) > 0 && !contains(m->genre,    genre)) continue;
                if (strlen(lang)  > 0 && !contains(m->language, lang))  continue;
                if (year > 0           && m->year != year)               continue;
                if (lcnt < max_out) local[lcnt++] = *m;
            }

            /* Thread-safe merge into shared output array */
            #pragma omp critical
            {
                int space = max_out - shared_count;
                int copy  = (lcnt < space) ? lcnt : space;
                if (copy > 0) {
                    memcpy(&out[shared_count], local, copy * sizeof(Movie));
                    shared_count += copy;
                }
            }
            free(local);
        }
    }

    return shared_count;
}

/* ─── Sort by Rating Descending ─────────────────────────── */

int cmp_rating(const void *a, const void *b) {
    float ra = ((Movie *)a)->rating;
    float rb = ((Movie *)b)->rating;
    if (rb > ra) return  1;
    if (rb < ra) return -1;
    return 0;
}

/* ─── Display Results ────────────────────────────────────── */

void print_line(void) {
    printf("  +----+------------------------------------------+--------------------+-----------+------+--------+\n");
}

void display_results(Movie *res, int count) {
    int show = (count < TOP_N) ? count : TOP_N;

    printf("\n");
    print_line();
    printf("  | %-2s | %-40s | %-18s | %-9s | %-4s | %-6s |\n",
           "No", "Movie Title", "Genre", "Language", "Year", "Rating");
    print_line();

    if (show == 0) {
        printf("  |  No movies found. Try different Genre / Language / Year.                                     |\n");
        print_line();
        return;
    }

    for (int i = 0; i < show; i++) {
        char title[41];
        strncpy(title, res[i].title, 40); title[40] = '\0';

        char rating_str[10];
        if (res[i].rating > 0.0f)
            sprintf(rating_str, "%.1f/10", res[i].rating);
        else
            strcpy(rating_str, "N/A");

        printf("  | %-2d | %-40s | %-18s | %-9s | %-4d | %-6s |\n",
               i + 1, title, res[i].genre, res[i].language,
               res[i].year, rating_str);
    }

    print_line();
    printf("  Showing top %d of %d total matching movies (sorted by rating)\n",
           show, count);
}

/* ─── Main ────────────────────────────────────────────────── */

int main(void) {

    /* ── Banner ── */
    printf("\n");
    printf("  +----------------------------------------------------------+\n");
    printf("  |    PARALLEL MOVIE RECOMMENDATION SYSTEM  (OpenMP)        |\n");
    printf("  |    HPC Project  |  Indian Cinema Dataset                  |\n");
    printf("  +----------------------------------------------------------+\n\n");

    /* ── Load Dataset ── */
    printf("  Loading movies.csv ...\n");
    if (load_movies("movies.csv") <= 0) return 1;
    printf("  Loaded %d movies  |  Using %d OpenMP threads\n\n",
           total_movies, NUM_THREADS);

    /* ── Get User Input ── */
    char genre[MAX_GENRE] = "";
    char lang[MAX_LANG]   = "";
    int  year             = 0;

    printf("  +----------------------------------------------------------+\n");
    printf("  |              ENTER YOUR PREFERENCES                      |\n");
    printf("  +----------------------------------------------------------+\n\n");

    /* Genre */
    printf("  Genres   : Action, Drama, Comedy, Thriller, Romance,\n");
    printf("             Horror, Biography, Crime, Unknown\n");
    printf("  Genre    (press Enter to skip): ");
    fgets(genre, sizeof(genre), stdin);
    genre[strcspn(genre, "\n")] = '\0';
    trim(genre);

    /* Language */
    printf("\n  Languages: Hindi, Telugu, Tamil, Malayalam,\n");
    printf("             Kannada, Bengali, English\n");
    printf("  Language (press Enter to skip): ");
    fgets(lang, sizeof(lang), stdin);
    lang[strcspn(lang, "\n")] = '\0';
    trim(lang);

    /* Year */
    printf("\n  Year     (e.g. 2020, press Enter to skip): ");
    char ybuf[20] = "";
    fgets(ybuf, sizeof(ybuf), stdin);
    ybuf[strcspn(ybuf, "\n")] = '\0';
    year = atoi(ybuf);

    /* ── Confirm Search ── */
    printf("\n  +----------------------------------------------------------+\n");
    printf("  |  Searching ...                                           |\n");
    printf("  |  Genre    : %-44s|\n", strlen(genre) > 0 ? genre : "Any");
    printf("  |  Language : %-44s|\n", strlen(lang)  > 0 ? lang  : "Any");
    printf("  |  Year     : %-44s|\n", year > 0 ? ybuf : "Any");
    printf("  +----------------------------------------------------------+\n");

    /* ── Allocate Result Buffers ── */
    Movie *serial_res   = (Movie *)malloc(total_movies * sizeof(Movie));
    Movie *parallel_res = (Movie *)malloc(total_movies * sizeof(Movie));
    if (!serial_res || !parallel_res) {
        printf("  [ERROR] Memory allocation failed.\n");
        return 1;
    }

    /* ════════════════════════════════
     *  SERIAL RUN (baseline timing)
     * ════════════════════════════════ */
    printf("\n  Running SERIAL   filter...");
    double t1       = omp_get_wtime();
    int    s_count  = filter_serial(genre, lang, year, serial_res, total_movies);
    double t2       = omp_get_wtime();
    double s_time   = t2 - t1;
    qsort(serial_res, s_count, sizeof(Movie), cmp_rating);
    printf("  found %d movies  [%.6f sec]\n", s_count, s_time);

    /* ════════════════════════════════
     *  PARALLEL RUN
     * ════════════════════════════════ */
    printf("  Running PARALLEL filter...");
    double t3       = omp_get_wtime();
    int    p_count  = filter_parallel(genre, lang, year, parallel_res, total_movies);
    double t4       = omp_get_wtime();
    double p_time   = t4 - t3;
    qsort(parallel_res, p_count, sizeof(Movie), cmp_rating);
    printf("  found %d movies  [%.6f sec]\n", p_count, p_time);

    /* ── Performance Summary ── */
    printf("\n  +----------------------------------------------------------+\n");
    printf("  |              HPC PERFORMANCE METRICS                    |\n");
    printf("  +----------------------------------------------------------+\n");
    printf("  |  Dataset size       : %-33d |\n", total_movies);
    printf("  |  Threads used       : %-33d |\n", NUM_THREADS);
    printf("  |  Serial   time      : %-27.6f sec |\n", s_time);
    printf("  |  Parallel time      : %-27.6f sec |\n", p_time);
    if (p_time > 0.0) {
        double speedup = s_time / p_time;
        double effic   = (speedup / NUM_THREADS) * 100.0;
        printf("  |  Speedup            : %-27.3f x   |\n", speedup);
        printf("  |  Parallel Efficiency: %-27.2f %%  |\n", effic);
    }
    printf("  +----------------------------------------------------------+\n");

    /* ── Show Results ── */
    printf("\n  +----------------------------------------------------------+\n");
    printf("  |          TOP %2d RECOMMENDED MOVIES                      |\n", TOP_N);
    printf("  +----------------------------------------------------------+\n");
    display_results(parallel_res, p_count);

    /* ── Cleanup ── */
    free(serial_res);
    free(parallel_res);

    printf("\n  Done! Thank you for using the Movie Recommendation System.\n\n");
    return 0;
}
