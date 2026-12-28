# Data

- **Dataset:** MVTec AD, 15 categories of objects and textures, over 5,000 images. Training images are all good; test images are good or defective, with a pixel mask of each defect.
- **Categories used:** `bottle` (large defects), `pill` (most varied defects), `capsule` (small defects).

  | Category | Good, train | Good, test | Defective, test | Defect types |
  |---|---|---|---|---|
  | `bottle` | 209 | 20 | 63 | 3 |
  | `pill` | 267 | 26 | 141 | 7 |
  | `capsule` | 219 | 23 | 109 | 5 |

- **Checked:** every defective image has its mask. Images are square, 800 to 1,000 pixels per side.
- **Licence:** CC BY-NC-SA 4.0, non-commercial use only. Checked on the [official page](https://www.mvtec.com/company/research/datasets/mvtec-ad) on 28 December 2026.
- **In this repo:** the dataset is not included; `make data` downloads it from MVTec. Any figure showing its images carries this credit and is shared under the same licence:
  > Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, https://www.mvtec.com/company/research/datasets/mvtec-ad
- **Split:** see [validation.md](validation.md).
