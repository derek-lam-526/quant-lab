"""
Simulates Markov Regime-Switching Monte Carlo paths.
"""

from __future__ import annotations

import numpy as np

def simulate_regime_switching(
    returns_bull: np.ndarray,
    returns_bear: np.ndarray,
    n_sims: int,
    T: int,
    p_bull_bull: float = 0.95,
    p_bear_bear: float = 0.90,
) -> np.ndarray:
    """
    Simulates returns jumping between a Bull and Bear regime using a Markov chain.
    p_bull_bull: probability of staying in bull given current is bull
    p_bear_bear: probability of staying in bear given current is bear
    
    returns_bull: Empirical historical returns designated as 'bull'
    returns_bear: Empirical historical returns designated as 'bear'
    """
    sims = np.zeros((n_sims, T))
    
    for s in range(n_sims):
        # 0 = Bull, 1 = Bear
        # Start in bull usually
        current_state = 0
        
        path = np.zeros(T)
        for t in range(T):
            # Sample return from current state
            if current_state == 0:
                path[t] = np.random.choice(returns_bull)
                # Transition?
                if np.random.random() > p_bull_bull:
                    current_state = 1
            else:
                path[t] = np.random.choice(returns_bear)
                # Transition?
                if np.random.random() > p_bear_bear:
                    current_state = 0
                    
        sims[s, :] = path
        
    return sims
