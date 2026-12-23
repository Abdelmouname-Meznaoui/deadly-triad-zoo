import numpy as np


def random_mdp(S,A,seed=0):
    rng =np.random.default_rng(seed)
    P=rng.dirichlet(np.ones(S),size=(S,A))
    r=rng.uniform(size=(S,A))
    return P,r


def test_rows_sum_to_one():
    P,_ = random_mdp(10,3)
    print(P.shape)
    assert np.allclose(P.sum(-1),1)


test_rows_sum_to_one()