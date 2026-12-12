# Trading Positional Complexity vs Deepness in Coordinate Networks
### [Project Page](https://osiriszjq.github.io/complex_encoding) | [Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136870142.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


[Jianqiao Zheng](https://github.com/osiriszjq/),
[Sameera Ramasinghe](https://scholar.google.pl/citations?user=-j0m9aMAAAAJ&hl=en),
[Xueqian Li](https://lilac-lee.github.io/),
[Simon Lucey](https://www.adelaide.edu.au/directory/simon.lucey)<br>
The University of Adelaide

This is the official implementation of the paper "Trading Positional Complexity vs Deepness in Coordinate Networks", which has been accepted to ECCV 2022.

#### Illustration of different methods to extend 1D encoding
![Illustration of different methods to extend 1D encoding](imgs/simple_complex_encoding.png)
    
    
## Google Colab
[![Explore Siren in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/osiriszjq/complex_encoding/blob/main/complex_encoding.ipynb)<br>
If you want to try out our new complex encoding, we have written a [Colab](https://colab.research.google.com/github/osiriszjq/complex_encoding/blob/main/complex_encoding.ipynb) with the following experiments:
* simple encoding for 2D image reconstruction with separable coordinates
* complex encoding for 2D image reconstruction with separable coordinates
* closed-form solution of complex encoding for 2D image reconstruction with separable coordinates.
* simple encoding for 3D video reconstruction with non-separable coordinates
* complex encoding for 3D video reconstruction with non-separable coordinates


## Dataset
The datasets used in the experiments can be found in [Google Drive](https://drive.google.com/drive/folders/1yLVG1WT5i9PxchNqAb84nJdHuLlNPCj4?usp=sharing). The image data is from [Random Fourier Frequency](https://github.com/tancik/fourier-feature-networks) and the video data is from [YouTube](https://research.google.com/youtube-bb/).


## Citation
```bibtex
@inproceedings{zheng2022trading,
    title={Trading Positional Complexity vs Deepness in Coordinate Networks},
    author={Zheng, Jianqiao and Ramasinghe, Sameera and Li, Xueqian and Lucey, Simon},
    booktitle={Computer Vision -- ECCV 2022},
    pages={144--160},
    publisher={Springer},
    volume={13687},
    year={2022}
}
```
