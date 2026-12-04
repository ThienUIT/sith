# Data and checkpoints

Run commands from the repository root. The release uses `data/` for inputs and `results/` for generated measurements. Download the assets for the paper item you plan to run.

## OpenCLIP and SITH inputs

```powershell
uv sync --locked --python 3.12 --no-dev --group reproduction
uv run --no-sync python scripts/download_dictionary.py --dictionary conceptnet
uv run --no-sync python scripts/download_model_data.py --model-name ViT-L-14 --pretrained laion2b_s32b_b82k
```

OpenCLIP retrieves the checkpoint for `ViT-L-14` / `laion2b_s32b_b82k` at first use. Prime the cache before invoking recorded offline runners. To fetch and check the model, run `uv run --no-sync python -c "import sith; sith.create_model('ViT-L-14','laion2b_s32b_b82k',device='cpu')"`.

| Input | Destination | Source or recipe |
| --- | --- | --- |
| ConceptNet text, one concept per row | `data/dictionaries/conceptnet.txt` | [Author download](https://drive.google.com/file/d/1v364gM1r8I_AhFhQZBJvYLiIcPPC_CIJ/view). Verified SHA-256 `006e2db8e2fabe32323afc9073861229fcba8a893f7045ace947aa4ed9c1d3b1`. |
| Additional Figure 9 text | `data/dictionaries/{efros,laion,wordnet}.txt` | Run `download_dictionary.py` once for each dictionary. Preserve text row order. |
| Dictionary embeddings and image mean | `data/models/ViT-L-14/laion2b_s32b_b82k/dictionaries/<dictionary>.pt` and `image_mean.pt` | [Author model data](https://drive.google.com/drive/folders/1zmNAyKwMW4UqXowePB4xIcdSCDgXT0aA). If the folder download is rate-limited, use the individual files or `scripts/encode_dictionary.py --dictionary conceptnet --device cuda --batch-size 128` for the embedding file. `scripts/compute_image_mean.py` is the recipe when recreating the mean from CC12M. Use the author mean when matching the archived ViT-L/14 run. |
| Paper PDF, for appendix extraction | `data/paper.pdf` | Download the paper with the supplement, matching PDF SHA-256 `34ae68eec9ff08147515b875f98e48d87206ac81d559df7131e52edd90f1a977` to reuse the recorded page offsets. A different PDF revision may require updating the extraction. [CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/html/Gentile_From_Weights_to_Concepts_Data-Free_Interpretability_of_CLIP_via_Singular_CVPR_2026_paper.html) · [arXiv](https://arxiv.org/abs/2603.24653). |
| ViT-L/14 decomposition | `data/models/ViT-L-14/laion2b_s32b_b82k/decompositions/` | Generate the K=5 tables input with the decomposition command in [the run guide](HUONG-DAN-CHAY.md). Figure 3 additionally writes a sweep in `fresh-codes/` under its run directory for Figure 4 and other consumers. |

## Dataset layout and splits

For manual setup, keep the metadata and class ordering in the loader and the archive's recorded protocol. Use `Get-FileHash -Algorithm SHA256 <file>` to check downloaded files against the relevant run manifest.

| Dataset | Placement and split | Download |
| --- | --- | --- |
| Flowers 102 | `data/flowers-102/jpg/` plus `metadata.csv` and `split_coop.csv`. Test has 2,463 images in this benchmark. | [Oxford image archive](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz) · [verified archive mirror](https://huggingface.co/datasets/XiN0919/FGVC/resolve/main/102flowers.tgz?download=true) · [loader metadata](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/flowers102/metadata.csv) · [CoOp split metadata](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/flowers102/split_coop.csv). The archive's expected MD5 is `52808999861908f626f3c1f4e79d11fa`. [Torchvision dataset source](https://github.com/pytorch/vision/blob/main/torchvision/datasets/flowers102.py). |
| FGVC-Aircraft | `data/fgvc-aircraft-2013b/data/` with `images/`, `variants.txt`, `images_variant_{train,val,test}.txt`. Test has 3,333 images. | [Dataset page](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) · [torchvision FGVC Aircraft loader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FGVCAircraft.html). |
| DTD | `data/dtd/images/` plus loader metadata and CoOp split. Test has 1,692 images in Table 5. | [Oxford archive](https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz) · [metadata](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/dtd/metadata.csv) · [CoOp split](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/dtd/split_coop.csv). |
| Oxford-IIIT Pet | `data/oxford-iiit-pet/images/` with `metadata.csv` and `split_coop.csv`. Use 3,669 test images. | [Oxford image archive](https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz) · [metadata](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/oxford_pets/metadata.csv) · [CoOp split](https://raw.githubusercontent.com/vturrisi/disef/refs/heads/main/fine-tune/artifacts/oxford_pets/split_coop.csv). |
| Stanford Cars | `data/stanford-cars/test/` plus loader metadata, labels and CoOp split. Use 8,041 test images. | [Kaggle archive used by loader](https://www.kaggle.com/api/v1/datasets/download/eduardo4jesus/stanford-cars-dataset) · [metadata, labels and splits](https://github.com/vturrisi/disef/tree/main/fine-tune/artifacts/stanford_cars). |
| Waterbirds | `data/waterbird_complete95_forest2water2/` with `metadata.csv` and image paths from it. Test has 5,794 images. Choose Qwen intervention strength on validation. | [Source archive](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz). Archive MD5 `9cde878366a5db3504d3a351d2afeae9` from SITH loader. |
| ImageNet-1K | `data/imagenet-1k/data/validation-*.parquet`. Use 50,000 validation examples from revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`. | Accept the terms and use your own account to access the [dataset card](https://huggingface.co/datasets/ILSVRC/imagenet-1k) and [recorded revision](https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/49e2ee26f3810fb5a7536bbf732a7b07389a47b5/data). |
| CC12M | `data/cc12m/cc12m-train-0000.tar`. The archived run records SHA-256 `2caf89277c63a8f0ce384232957ecbf9808fcb08e93811336adbf61326a79b66`. Figures 5–6 index the kept image set using the selected shard. | [WebDataset source used in the preparation script](https://huggingface.co/datasets/pixparse/cc12m-wds) · [Original URLs and captions](https://github.com/google-research-datasets/conceptual-12m). Check the tar's digest before treating it as the recorded sample. |
| CUB-200-2011 | Extract the official archive into `data/CUB_200_2011/`; keep `classes.txt`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt` and `images/`. The adaptation notebook uses seed 11 with 4,794 train, 1,200 validation and 5,794 official test images. | [Caltech download and terms](https://www.vision.caltech.edu/datasets/cub_200_2011/). Original `CUB_200_2011.tgz` MD5 `97eceeb196236b17998738112f37df78`. |

The original example in the run guide uses the author's loader to fetch Flowers when missing. The archived-protocol runners use prepared inputs so they can block network access during evaluation.

## Judge and Colab inputs

Use the notebooks linked from the [reproduction index](reproduction/README.md). Generate judge packets locally with the appropriate entry point. Transfer the blinded packet to Colab and keep its hash and model revision alongside returned scores. The controls for Figure 6 and Figure 8 have distinct gates. The exact author GPT-5-mini decisions for Waterbirds are an access dependency. The Qwen variants have their own recorded cohorts, checkpoints and references.

Optional appendix readers require `pypdf==7.1.1`. For those steps add `--with pypdf==7.1.1` to `uv run` so it can supply the optional PDF dependency without changing the core lock.
