# Fidelity and coherence

The full runner uses the sparse-code sweeps for Figures 3 and 9–11. The Figure 4 reconstruction reads the corresponding right-vector tensors from the same run.

For the alternate text judge, open [Coherence pilot](notebooks/SITH-Coherence-Colab.ipynb) and provide the run's work/hybrid/coherence-packet.json. Use the GPU runtime and the model revision declared in the notebook. Return the score JSON as inbox/coherence-pilot-scores.json and resume. The shared [judge module](../judging/README.md) handles the combined cohort and score validation.

The local solver builds from coordinate_descent.c. On Windows this requires the Visual Studio C++ compiler. The runner copies the compiled library into the run directory.
