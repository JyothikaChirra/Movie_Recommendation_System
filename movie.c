#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MAX 10000

typedef struct {
    char title[100];
    char genre[50];
    char language[50];
    int year;
    float rating;
} Movie;

Movie movies[MAX];
Movie filtered[MAX];
int total = 0;
int count = 0;

// ---------------- READ CSV ----------------
void readCSV() {
    FILE *file = fopen("indian movies.csv", "r");

    if (file == NULL) {
        printf("Error opening file!\n");
        exit(1);
    }

    char line[512];

    // Skip header
    fgets(line, sizeof(line), file);

    while (fgets(line, sizeof(line), file)) {
        char *token;

        // ID (skip)
        token = strtok(line, ",");

        // Title
        token = strtok(NULL, ",");
        if(token) strcpy(movies[total].title, token);

        // Year
        token = strtok(NULL, ",");
        if(token) movies[total].year = atoi(token);

        // Genre
        token = strtok(NULL, ",");
        if(token) strcpy(movies[total].genre, token);

        // Rating (if exists)
        token = strtok(NULL, ",");
        if(token) movies[total].rating = atof(token);
        else movies[total].rating = 0;

        // Language
        token = strtok(NULL, ",");
        if(token) strcpy(movies[total].language, token);

        total++;
    }

    fclose(file);
}

// ---------------- MAIN ----------------
int main() {
    readCSV();

    char user_genre[50], user_language[50];
    int user_year;

    printf("Enter Genre: ");
    scanf("%s", user_genre);

    printf("Enter Language: ");
    scanf("%s", user_language);

    printf("Enter Year: ");
    scanf("%d", &user_year);

    double start = omp_get_wtime();

    // -------- PARALLEL FILTERING --------
    #pragma omp parallel for
    for(int i = 0; i < total; i++) {
        if(strstr(movies[i].genre, user_genre) != NULL &&
           strcasecmp(movies[i].language, user_language) == 0 &&
           movies[i].year == user_year) {

            #pragma omp critical
            {
                filtered[count++] = movies[i];
            }
        }
    }

    // -------- SORTING --------
    for(int i = 0; i < count - 1; i++) {
        for(int j = i + 1; j < count; j++) {
            if(filtered[i].rating < filtered[j].rating) {
                Movie temp = filtered[i];
                filtered[i] = filtered[j];
                filtered[j] = temp;
            }
        }
    }

    double end = omp_get_wtime();

    // -------- OUTPUT --------
    printf("\n🎬 Recommended Movies:\n");
    for(int i = 0; i < count && i < 10; i++) {
        printf("%s | %s | %s | %d | %.1f\n",
               filtered[i].title,
               filtered[i].genre,
               filtered[i].language,
               filtered[i].year,
               filtered[i].rating);
    }

    printf("\n⏱ Execution Time: %f seconds\n", end - start);

    return 0;
}