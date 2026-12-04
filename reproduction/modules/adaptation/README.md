# Adaptation

For Figures 7 and 8, take the adaptation-source.zip and adaptation-source.zip.json from the same run's work folder. Upload both to the selected GPU runtime and set the notebook's bundle path.

| Jobs | Notebook |
| --- | --- |
| flowers-lora | [Flowers LoRA](notebooks/SITH-LoRA-Flowers-Colab.ipynb) |
| flowers-full-vo, pets-lora, pets-full-vo | [Flowers/Pets adaptation](notebooks/SITH-Adaptation-Colab-Flowers-Pets.ipynb) |
| cub-lora, cub-full-vo | [CUB adaptation](notebooks/SITH-Adaptation-Colab.ipynb) |

Keep the full profile and seed 11 for the reported protocol. The notebook runs the training Python module from the uploaded bundle. Transfer each resulting checkpoint ZIP to the run inbox under its job name, for example inbox/cub-lora.zip. On resume the importer checks the source and training hashes, job and recorded dataset splits before evaluating checkpoints and building the Figure 8 packet.
