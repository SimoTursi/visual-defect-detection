# Visual defect detection on industrial products

> Work in progress. Results will be added once they are computed.

A system that learns what a good part looks like, using only photos of good parts, then flags suspicious parts and shows where the problem is. It compares a simple convolutional autoencoder with PatchCore on the MVTec AD dataset.

![Good parts, defective parts and the true defect area](reports/figures/good_and_defective_parts.png)

*Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, [source](https://www.mvtec.com/company/research/datasets/mvtec-ad). This figure is shared under the same licence.*

## Run it

Needs Python 3.11.

```bash
make setup   # create the environment and install the libraries
make data    # download the dataset categories from MVTec
make figures # draw the figures
make test    # run the tests
```

## Data and licence

The dataset is [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann et al., CC BY-NC-SA 4.0, non-commercial use only). It is not included in this repo. See [docs/data.md](docs/data.md).
