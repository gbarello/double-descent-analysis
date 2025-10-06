# Double Descent Investigation

## Setup

I am using `uv` to manage dependencies. After installign `uv` a simple `uv sync` should get everything set up.

## Resources:

- Double Descent Demystified: Identifying, Interpreting & Ablating the Sources of a Deep Learning Puzzle https://arxiv.org/pdf/2303.14151

The authors explain that implicit regularization in the gradient descent procedure applies pressure to the over-parameterized solution to have small coefficients, which fixes the "divergent" values that coefficients take on when they are fitting noise patterns in the training data.

- https://numpy.org/doc/2.0/reference/generated/numpy.linalg.lstsq.html (in the over-parameterized case, numpy returns the solution with least square - i.e. it automatically applies a regularlization)

- https://online.stat.psu.edu/stat857/node/155/