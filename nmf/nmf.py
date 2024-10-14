import jax
import jax.numpy as jnp
import numpy.random as nprS
npr.seed(42)

@jax.jit
def update_G(B, G, X, alpha, beta):
    # This function will definitely need to be regularized
    L = G.shape[1]
    grad_r_pos = B.T @ jnp.ones_like(X)
    grad_r_neg = B.T @ (X/(B@G))
    grad_t_pos = 4*L *jnp.asarray([G[i,:]/jnp.sum(G[i,:]**2) for i in range(G.shape[0])])
    
    gt_plus = jnp.hstack((G[:,1:], G[:,-1:]))
    gt_minus = jnp.hstack((G[:,0:1], G[:,:-1]))
    sumgt = gt_plus + gt_minus
    
    grad_t_neg = 2 * L*  jnp.asarray([sumgt[i,:]/jnp.sum(G[i,:]**2) for i in range(G.shape[0])])
    grad_t_neg += 2 * L * jnp.asarray([G[i,:]*jnp.sum(G[i,1:]-G[i,:-1])/jnp.sum(G[i,:]) for i in range(G.shape[0])])

    onesmat = jnp.ones_like(G)
    grad_s_pos =jnp.asarray([onesmat[i,:]/jnp.sqrt(1/L*jnp.sum(G[i,:]**2)) for i in range(G.shape[0])])
    grad_s_neg = jnp.sqrt(L)* jnp.asarray([G[i,:]*jnp.sum(G[i,:])/(jnp.sum(G[i,:]**2))**(3/2) for i in range(G.shape[0])])
        
    grad_pos = grad_r_pos + alpha*grad_t_pos + beta*grad_s_pos
    grad_neg = grad_r_neg + alpha*grad_t_neg + beta*grad_s_neg
    G_updated = G * grad_neg / grad_pos
    return G_updated

@jax.jit
def update_B(B, G, X):
    update = X/(B@G)@(G.T)/(jnp.ones_like(X)@G.T)
    return B*update

@jax.jit
def nmf_approximation(spectrogram, rank=25, maxiter=500, alpha = 1e-2, beta = 1e-8):
    # Initialize the dictionary and the activation matrix using a random initialization
    B = jnp.abs(npr.rand(spectrogram.shape[0], rank))
    G = jnp.abs(npr.rand(rank, spectrogram.shape[1]))

    for i in range(maxiter):
        G = update_G(B, G, spectrogram, alpha = alpha, beta = beta)
        B = update_B(B, G, spectrogram)  # Here we update the dictionary

    return B, G