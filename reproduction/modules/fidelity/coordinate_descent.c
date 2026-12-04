/* Offline benchmark helper. The update and iteration limit follow SITH's _batched_nnls. */
#include <math.h>
#include <stddef.h>

#ifdef _WIN32
__declspec(dllexport)
#endif
void refine_nnls(
    const float *gram, const float *target, float *solution, float *previous,
    int batch_size, int width, int max_iterations, float tolerance
) {
    for (int iteration = 0; iteration < max_iterations; ++iteration) {
        float difference_norm_sq = 0.0f;
        float previous_norm_sq = 0.0f;
        for (int batch = 0; batch < batch_size; ++batch) {
            const size_t vector_offset = (size_t)batch * width;
            float *vector = solution + vector_offset;
            float *old = previous + vector_offset;
            for (int j = 0; j < width; ++j) {
                old[j] = vector[j];
            }
            for (int j = 0; j < width; ++j) {
                const float *row = gram + (vector_offset + j) * width;
                float inner_product = 0.0f;
                for (int k = 0; k < width; ++k) {
                    inner_product += row[k] * vector[k];
                }
                const float gradient = inner_product - target[vector_offset + j];
                vector[j] = fmaxf(0.0f, vector[j] - gradient / (row[j] + 1e-10f));
            }
            for (int j = 0; j < width; ++j) {
                const float difference = vector[j] - old[j];
                difference_norm_sq += difference * difference;
                previous_norm_sq += old[j] * old[j];
            }
        }
        if (sqrtf(difference_norm_sq) < tolerance * fmaxf(sqrtf(previous_norm_sq), 1e-10f)) {
            return;
        }
    }
}
