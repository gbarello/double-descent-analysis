import numpy as np

class LeastSquaresDataset:
    def __init__(
        self,
        noise_scale: float,
        W = None,
        b = None,
        in_dim: int|None = None,
        out_dim: int | None = None,
        noise_W = None,
        noise_b = None,    
    ):
        if W is None or b is None:
            assert in_dim is not None and out_dim is not None
            if W is None:   
                W = np.random.normal(0,1,size = (out_dim, in_dim))
            if b is None:
                b = np.random.normal(0,1,size = out_dim)
        else:
            out_dim, in_dim = W.shape
            assert b.shape[0] == out_dim

        self.W = W
        self.b = b

        self.noise_scale = noise_scale

        self.in_dim = in_dim
        self.out_dim = out_dim
        
        if noise_W is None:
            noise_W = np.eye(self.out_dim)
        if noise_b is None:
            noise_b = np.zeros(self.out_dim)

        self.noise_var = np.dot(noise_W.T, noise_W)
        self.noise_b = noise_b

    def sample_dataset(self, n_samples: int)->tuple[np.array, np.array]:
        inputs = np.random.normal(0,1,(n_samples, self.in_dim))

        outputs = np.tensordot(inputs, self.W, axes = [[1],[1]]) + self.b[None]


        noise = np.random.multivariate_normal(self.noise_b, self.noise_var, (n_samples))

        outputs += self.noise_scale * noise

        return inputs, outputs