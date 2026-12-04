# Hướng dẫn chạy SITH

SITH phân rã ma trận Value–Output (VO) của từng attention head trong CLIP rồi dùng COMP để diễn giải các vector kỳ dị bằng khái niệm văn bản. Gói này chứa thư viện, mã chuẩn bị dữ liệu và các trình đánh giá đi cùng mã nguồn tác giả. Trích dẫn và giấy phép MIT nằm trong [README của dự án](README.md) và [LICENSE](LICENSE).

## 1. Cài môi trường trên Windows

Giải nén ZIP, mở PowerShell trong thư mục `SITH` chứa `pyproject.toml`. Cài [uv](https://docs.astral.sh/uv/getting-started/installation/) nếu lệnh `uv --version` chưa chạy được.

```powershell
uv python install 3.12
uv sync --locked --python 3.12 --no-dev --group reproduction
uv run --no-sync python -c "import torch, sith; print('SITH:', sith.__file__); print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

`uv` tạo `.venv` ngay dưới `SITH`. Trên Windows x64 với Python 3.12, lockfile của gói chọn PyTorch `2.11.0+cu128` và torchvision `0.26.0+cu128`. Ví dụ có `--device cuda` cần GPU NVIDIA, driver tương thích và kết quả `CUDA: True`. Dành dung lượng cho các gói Python, checkpoint OpenCLIP khoảng 1,7 GB và tensor ConceptNet khoảng 4,2 GB, cùng dữ liệu đánh giá tải riêng.

### Kiểm tra nhanh thuật toán trên CPU

Lệnh này chạy COMP với từ điển giả lập 3 khái niệm, kiểm tra đúng hệ số và in `COMP OK`. Có thể chạy ngay sau khi cài môi trường, trước khi tải checkpoint và dataset.

```powershell
uv run --no-sync python -c "import torch; from sith.sdl import coherent_orthogonal_matching_pursuit as comp; d=torch.eye(3); x=d[1]; codes=comp(x,d,max_sparsity=1,coh=0.3); torch.testing.assert_close(codes,x); print('COMP OK')"
```

## 2. Chuẩn bị dữ liệu cho ViT-L/14

Chạy tại thư mục gốc của bản giải nén. Lần chạy đầu cần kết nối mạng để tải tài nguyên. OpenCLIP tự tải checkpoint `laion2b_s32b_b82k` vào cache khi khởi tạo mô hình.

```powershell
uv run --no-sync python scripts/download_dictionary.py --dictionary conceptnet
uv run --no-sync python scripts/download_model_data.py --model-name ViT-L-14 --pretrained laion2b_s32b_b82k
```

Kiểm tra đủ ba đường dẫn trước khi chạy phân rã. Nếu tải tự động qua Google Drive gặp hạn mức, lấy tệp từ [từ điển ConceptNet](https://drive.google.com/file/d/1v364gM1r8I_AhFhQZBJvYLiIcPPC_CIJ/view) và [thư mục tài nguyên ViT-L/14 của tác giả](https://drive.google.com/drive/folders/1zmNAyKwMW4UqXowePB4xIcdSCDgXT0aA) rồi đặt theo cây bên dưới. Nếu thư mục tài nguyên chỉ có `image_mean.pt`, có thể tự tạo tensor từ điển bằng `uv run --no-sync python scripts/encode_dictionary.py --dictionary conceptnet --batch-size 128 --device cuda` sau khi có `conceptnet.txt`.

```text
data/
  dictionaries/
    conceptnet.txt
  models/ViT-L-14/laion2b_s32b_b82k/
    image_mean.pt
    dictionaries/
      conceptnet.pt
    decompositions/    # tạo ở bước 3 nếu còn thiếu
```

Các chỉ số concept trong tensor bám theo thứ tự dòng trong `conceptnet.txt`. Dùng đúng cặp tệp embedding/text tương ứng. `image_mean.pt` là trung bình embedding ảnh CC12M do tác giả cung cấp. Có thể dùng lại tệp này để chạy ví dụ.

## 3. Chạy phân rã và đo fidelity

Dùng mô hình mặc định ViT-L/14 `laion2b_s32b_b82k`. Nếu đã có đủ bốn tệp tương ứng trong `decompositions/`, chuyển thẳng đến lệnh đánh giá. Lệnh dưới đây tạo các tệp còn thiếu cho layer 20–23, với right singular vectors, rank 64, fold LayerNorm, COMP λ = 0,3 và K = 5.

```powershell
uv run --no-sync python scripts/decompose.py --layers 20 21 22 23 --rank 64 --method comp-0.3 --sparsity 5 --dictionary conceptnet --sv-type right --fold-ln --device cuda --batch-size 8
```

Kết quả nằm ở `data/models/ViT-L-14/laion2b_s32b_b82k/decompositions/`. Mỗi tệp chứa tensor `scores` và `indices` có kích thước `(16, 64, 5)` với cấu hình trên. Để đo cosine fidelity của layer 23 bằng script CPU của tác giả, chạy lệnh sau. Bước này cần đủ RAM để nạp và chuẩn hóa tensor ConceptNet.

```powershell
$modelData = 'data/models/ViT-L-14/laion2b_s32b_b82k'
$layer23 = "$modelData/decompositions/layer-23_right_foldln_conceptnet_comp-0.3_sparsity-5.pt"
uv run --no-sync python reproduction/common/evaluators/fidelity/compute_fidelity.py $layer23
```

Đầu ra gồm thống kê cosine theo head và dòng `Overall fidelity`. Để thử pipeline phân rã trước, có thể chạy riêng `--layers 23`. Bài phân loại dưới đây cần đủ layer 20–23.

## 4. Chạy phân loại zero-shot

Ví dụ Flowers 102 chạy cả baseline và mô hình sau khi SITH chỉnh singular values trên test split. Script tự tải ảnh và metadata vào `data/` nếu thiếu.

```powershell
uv run --no-sync python reproduction/common/evaluators/classification/test.py --dataset flowers --layers 20 21 22 23 --fold-ln --filter-dictionary --class-sparsity 10 --offset 0.3 --min-threshold 0.8 --batch-size 8 --num-workers 0 --device cuda
```

Hai dòng `Original model accuracy` và `Edited model accuracy` là top-1 accuracy dạng tỷ lệ. Thay `flowers` bằng `aircraft` hoặc `textures` để chạy FGVC-Aircraft hoặc DTD. Nếu gặp lỗi bộ nhớ GPU, chạy từng dataset tuần tự và thử giảm `--batch-size`. Nếu chỉ có CPU, dùng bài kiểm tra nhanh ở bước 1. Các lệnh phân rã và phân loại nhận `--device cpu`, với thời gian chạy và nhu cầu RAM cao hơn bài kiểm tra nhanh.

Kiểm tra bản nộp với dữ liệu và bốn tệp phân rã đã có sẵn trên RTX 5060 Ti 16 GB cho kết quả Flowers 102 là `0.7653` trước chỉnh sửa và `0.7698` sau chỉnh sửa trên 2.463 ảnh test.

## 5. Tái lập Table/Figure và đối chiếu

Mở [chỉ mục Table/Figure](reproduction/README.md) để chọn số mục trong paper. Xem [hướng dẫn dữ liệu](DATA.md) để biết nguồn tải, split và bố cục. Với Table 5, runner bên dưới tái lập giao thức đã lưu và xuất số ảnh đúng trước/sau chỉnh sửa.

```powershell
uv run --no-sync python reproduction/run.py table-05 --step flowers
uv run --no-sync python reproduction/compare.py table-05 "results/manual/tables/table-05/table5-repo-codes-flowers.json" --native
```

Nếu có ZIP kết quả, giải nén rồi truyền `measurements.csv` của đúng Table/Figure vào `reproduction/compare.py`. Dùng file SHA-256 và manifest để kiểm tra gói. Với mục cần Colab hoặc judge, làm theo notebook và cấu hình được dẫn từ chỉ mục.
