import numpy as np
from scipy.linalg import eigh_tridiagonal

def exact_recursion_quotes(Q: int, gamma: float, k: float, A: float, mid_price_vol: float, return_lam_r = False):
    """
    Given the smallest eigenvalue of M we can find the ln ratio of consecutive entries in the corresponding eigenvector via a recursion from the top and bottom.
    In theory we could also do one recursion going from the top to the bottom or vice versa however due to the bell curve shaped eigenvector it results in much
    less errors to do two recursions that meet in the middle of the eigenvector.

    Parameters:
        Q: int - maximum inventory in units of your quote size, thus lots
        gamma: float - Risk aversion factor, cannot be estimated or calculated, must be chosen  
        k: float - Rate of decay of probability of being filled as a function of the distance from mid-price
        A: float - Arrival rate of fills at mid-price
        mid_price_vol: float - Volatility of mid-price per square root time (timescale must be determined)
        return_lam_r: bool - returns the corresponding eigenvalue if true for testing purposes
    
    Returns:
        q_vec: np.ndarray - Array of inventory values
        bid_vec: np.ndarray - Lookup table with optimal bid distance, first row is Q inventory last row is -Q
        ask_vec: np.ndarray - Lookup table with optimal ask distance, first row is Q inventory last row is -Q
    """

    alpha = (k / 2) * gamma * (mid_price_vol ** 2)
    eta = A * ((1 + (gamma / k)) ** (-(1 + k / gamma)))
    q_vec = np.arange(Q, -Q - 1, -1)

    main_diag = alpha * (q_vec ** 2)
    off_diag = np.full(2*Q, -eta)

    lam = eigh_tridiagonal(main_diag, off_diag, select='i', select_range=(0,0), eigvals_only=True)[0]

    # Using the structure of the matrix M as defined in the paper we can find a recursion for the consecutive ratios
    # Let f denote the eigenvector corresponding to this smallest eigenvalue
    # Let f_q denote the entry in this eigenvector corresponding to inventory level of q for q in {Q,Q-1,...,-Q}

    D = (alpha * q_vec**2 - lam) / eta

    # r_vec[i] = f_{q+1} / f_q  for q = Q - 1 - j, j = 0, ..., 2Q - 1
    r_vec = np.empty(2*Q)
    r_vec[0] = 1.0 / D[0]
    r_vec[-1] = D[-1]

    for i in range(1,Q):
        r_vec[i] = 1.0 / (D[i] - r_vec[i -1])
        r_vec[2*Q - 1 - i] = D[2*Q - i] - 1.0 / r_vec[2*Q - i]


    shift_term = 1 / gamma * np.log(1 + gamma / k)
    ln_r_vec = np.log(r_vec) / k

    bid_vec = np.full(2*Q + 1, np.nan)
    ask_vec = np.full(2*Q + 1, np.nan)
    bid_vec[1:] = shift_term - ln_r_vec
    ask_vec[:-1] = shift_term + ln_r_vec

    if return_lam_r:
        return q_vec, bid_vec, ask_vec, lam, r_vec
    else:
        return q_vec, bid_vec, ask_vec