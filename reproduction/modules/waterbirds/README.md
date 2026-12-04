# Waterbirds

The Table 3 runner measures the baseline, the TextSpan arm and the group's validation-selected judge variant. Run the [Waterbirds notebook](notebooks/SITH-Waterbirds-Colab.ipynb) using work/hybrid/waterbirds-packet.json. After the GPU run, return its score JSON as inbox/waterbirds-scores.json and resume.

The local importer checks the packet digest, source commit, dictionary, code files, model identity and item coverage. Selection uses validation and the recorded test controls. The direct evaluator for the author's model-editing protocol sits in reproduction/common/evaluators/spurious/ and uses the corresponding original judge decisions.
