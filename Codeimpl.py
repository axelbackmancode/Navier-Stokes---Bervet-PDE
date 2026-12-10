import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.patches as Patch
# from scipy.sparse import diags, eye, kron
import scipy.sparse as sp
# from scipy.sparse.linalg import splu
import scipy.sparse.linalg as spla


########### Comp grid ############
def MAC_grid(L, H, N1, N2):
    h1 = L/N1
    h2 = H/N2

    xf = np.linspace(0,L, N1+1)
    yf = np.linspace(0,H,N2+1 )

    xc = (xf[:-1]+xf[1:])/2
    yc = (yf[:-1]+yf[1:])/2

    Xp, Yp = np.meshgrid(xc,yc, indexing='ij')
    Xu, Yu = np.meshgrid(xf, yc, indexing='ij')
    Xv, Yv = np.meshgrid(xc, yf, indexing='ij')

    return h1, h2, Xp, Yp, Xu, Yu, Xv, Yv

############ finite differnec formulas ############
def pressure_gradient(p,h1,h2):
    px = (p[1:,:] - p[:-1, :])/h1
    py = (p[:,1:]-p[:,:-1])/h2
    return px, py

############ diffusion term ############
def laplacian(u,v,ug,vg, h1,h2):
    uxx = (u[2:,:]-2*u[1:-1,:]+u[:-2,:])/h1**2
    uyy = (ug[1:-1,2:]-2*ug[1:-1, 1:-1]+ug[1:-1,:-2])/h2**2
    vxx = (vg[2:,1:-1]-2*vg[1:-1,1:-1]+vg[:-2,1:-1])/h1**2
    vyy = (v[:,2:]-2*v[:,1:-1]+v[:,:-2])/h2**2
    return uxx + uyy, vxx + vyy

############ Convection ############
def convection(u,v,ug,vg, h1,h2):
    ux = (u[2:,:] - u[:-2,:]) / (2*h1)
    uy = (ug[1:-1,2:] - ug[1:-1,:-2]) / (2*h2)

    v_at_uloc = 0.25 * (v[:-1,:-1]+v[:-1,1:]+v[1:,:-1]+v[1:,1:])
    Cu = u[1:-1,:]*ux + v_at_uloc*uy

    vx = (vg[2:,1:-1] - vg[:-2,1:-1]) / (2*h1)
    vy = (v[:, 2:] - v[:, :-2]) / (2*h2)


    u_at_uloc = 0.25 * (u[:-1,:-1]+u[:-1,1:]+u[1:,:-1]+u[1:,1:])
    Cv = u_at_uloc*vx + v[:,1:-1]*vy

    return Cu, Cv

############ Divergence ############
def divergence(u, v, h1, h2):
    ux = (u[1:, :] - u[:-1, :]) / h1
    vy = (v[:, 1:] - v[:, :-1]) / h2
    return ux + vy

############ Velocity BC ############
def velocity_BC(u, v, H, U, problem, h1=None, h2=None, Ls=None, Hs=None, predictor = False):
    N2 = u.shape[1]
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    if problem == "cavity":
        u[0, :] = 0.0
        u[-1, :] = 0.0

    if problem == "channel":
        y = (np.arange(N2) + 0.5) * H / N2
        u[0, :] = 4 * U * (y / H) * (1 - y / H)
        if predictor:
            u[-1, :] = u[-2, :]

    elif problem == "backward-facing":
        y = (np.arange(N2) + 0.5) * H / N2
        In = y > Hs
        Hin = H-Hs
        u[0,:] = 0

        u[0,In] = 4*U*(y[In]-Hs)/Hin*(1-(y[In]-Hs)/Hin)

        i_s = int(round(Ls / h1))
        j_s = int(round(Hs / h2))
        u[:i_s + 1, :j_s] = 0.0
        v[:i_s, :j_s + 1] = 0.0

        # Outflow at x = L during predictor step (du/dx = 0)
        if predictor:
            u[-1, :] = u[-2, :]



############ Ghost values ############
def ghost_values(u, v, U, problem, h1=None, h2=None, Ls=None, Hs=None):
    N1 = v.shape[0]
    N2 = u.shape[1]
    ug = np.zeros((N1 + 1, N2 + 2))
    ug[:, 1:-1] = u
    vg = np.zeros((N1 + 2, N2 + 1))
    vg[1:-1, :] = v
    ug[:, 0] = -u[:, 0]
    vg[0, :] = -v[0, :]

    if problem == "cavity":
        ug[:, -1] = 2 * U - u[:, -1]
        vg[-1, :] = -v[-1, :]

    elif problem in ["channel","backward-facing"]:
        ug[:, -1] = -u[:, -1]
        vg[-1, :] = v[-1, :]
        if problem == "backward-facing":
            i_s = int(round(Ls/h1))
            j_s = int(round(Hs/h2))
            ug[:i_s, j_s] = -u[:i_s, j_s]
            vg[i_s, :j_s] = -v[i_s, :j_s]


    return ug, vg

############ Predstep. ############
def prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=None, Hs=None):
    N1, N2 = p.shape

    # -------------------------------------------------
    # Step 1: Evaluate spatial differential operators
    # -------------------------------------------------
    ug, vg = ghost_values(u, v, U, problem, h1=h1, h2=h2, Ls=Ls, Hs=Hs)
    Cu, Cv = convection(u, v, ug, vg, h1, h2)
    Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
    px, py = pressure_gradient(p, h1, h2)

    # -------------------------------------------------
    # Step 2: Prediction
    # -------------------------------------------------
    us = u.copy()
    vs = v.copy()
    us[1:-1, :] = u[1:-1, :] + dt * (-Cu - px/rho + nu*Lu)
    vs[:, 1:-1] = v[:, 1:-1] + dt * (-Cv - py/rho + nu*Lv)
    # Impose boundary conditions on predicted velocities
    velocity_BC(us, vs, H, U, problem, h1=h1, h2=h2, Ls=Ls, Hs=Hs, predictor=True)
    return us, vs


############ Poisson ############
def Poisson_matrix(N1, N2, h1, h2, problem, Ls=None, Hs=None):
    N = N1 * N2
    # Sparse format for A
    A = sp.lil_matrix((N, N))
    ax = 1 / h1**2
    ay = 1 / h2**2

    for j in range(N2):
        for i in range(N1):
            k = i + N1*j
            # West neighbor
            if i > 0:
                A[k, k-1] = ax
                A[k, k] -= ax
            # East neighbor
            if i < N1-1:
                A[k, k+1] = ax
                A[k, k] -= ax
            elif problem in ["channel","backward-facing"]:
                # Dirichlet condition: phi = 0 at outlet
                A[k, k] -= 2*ax
            # South neighbor
            if j > 0:
                A[k, k-N1] = ay
                A[k, k] -= ay
            # North neighbor
            if j < N2-1:
                A[k, k+N1] = ay
                A[k, k] -= ay
    # Remove the constant null space for the cavity
    if problem == "cavity":
        A[0, :] = 0.0
        A[0, 0] = 1.0

    if problem == "backward-facing":
        i_s = int(round(Ls/h1))
        j_s = int(round(Hs/h2))
        for j in range(j_s):
            for i in range(i_s):
                k = i + N1*j
                A[k, :] = 0.0
                A[:, k] = 0.0
                A[k, k] = 1.0
                # Adjust adjacent fluid diagonals (Neumann BC on step walls)
                if i + 1 == i_s:
                    A[k+1, k+1] += ax
                if j + 1 == j_s:
                    A[k+N1, k+N1] += ay
    # convert A to csc format and return it
    return A.tocsc()

############ Projection ############
def projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem, Ls=None, Hs=None):
    N1, N2 = p.shape
    # Divergence before projection
    div_star = divergence(us, vs, h1, h2)

    # -------------------------------------------------
    # Solving Poisson equation
    # -------------------------------------------------
    b = (rho/dt) * div_star
    if problem == "backward-facing":
        b[:int(round(Ls/h1)), :int(round(Hs/h2))] = 0.0

    # Convert the 2D array to a vector
    rhs = b.flatten(order="F")
    # Pressure reference for pure Neumann conditions
    if problem == "cavity":
        rhs[0] = 0.0
    # Solve the Poisson equation
    phi = solve_poisson(rhs)
    # Convert the solution back to a 2D array
    phi = phi.reshape((N1, N2), order="F")

    # -------------------------------------------------
    # Velocity correction
    # -------------------------------------------------
    phix, phiy = pressure_gradient(phi, h1, h2)
    un = us.copy()
    vn = vs.copy()
    un[1:-1, :] = us[1:-1, :] - (dt/rho)*phix
    vn[:, 1:-1] = vs[:, 1:-1] - (dt/rho)*phiy
    # Correct the outlet normal velocity
    if problem in ["channel", "backward-facing"]:
        un[-1, :] = us[-1, :] + (2*dt/(rho*h1)) * phi[-1, :]

    # Preserve prescribed normal velocities
    velocity_BC(un, vn, H, U, problem, h1=h1, h2=h2, Ls=Ls, Hs=Hs, predictor=False)
    

    # -------------------------------------------------
    # Pressure update
    # -------------------------------------------------
    pn = p + phi
    # Divergence after projection
    div_new = divergence(un, vn, h1, h2)
    return un, vn, pn, div_star, div_new


########### Time step ############
def time_step(u, v, h1, h2, nu, C = 0.5):
    umax = np.max(np.abs(u))
    vmax = np.max(np.abs(v))
    # Convective restriction
    speed = umax/h1 + vmax/h2
    dt_conv = 1/speed if speed > 0 else np.inf
    # Diffusive restriction
    dt_diff = 1 / (2*nu*(1/h1**2 + 1/h2**2))
    # Additional convection-diffusion restriction
    speed2 = umax**2 + vmax**2
    dt_cd = 2*nu/speed2 if speed2 > 0 else np.inf
    dt = C * min(dt_conv, dt_diff, dt_cd)
    return dt


def conservation_of_mass(un, vn, h1, h2):
    DIV = divergence(un, vn, h1, h2)
    
    # Nettoflödesfel (Q_out - Q_in)
    net_mass_flux = np.sum(DIV) * h1 * h2
    # Största lokala divergensfelet i någon enskild cell
    max_div = np.max(np.abs(DIV))
    
    conserved = (abs(net_mass_flux)) and (max_div)
    print(f"Net mass flux error: {net_mass_flux:.3e}, max |div|: {max_div:.3e} -> Conserved: {conserved}")
    return conserved


######################## Main ########################
def mainA(part=None):
    def mainA1():
        L = 12.0
        H = 4.0
        N1 = 16
        N2 = 32
        N3 = 64
        U = 1.0
        problem = 'cavity'
        consmass = conservation_of_mass(L, H, N1, N1)
        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N1)

        p = np.zeros_like(Xp)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)

        DIV = divergence(u, v, h1, h2)
        ug, vg = ghost_values(u, v, U, problem)
        px, py = pressure_gradient(p, h1, h2)
        Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
        Cu, Cv = convection(u, v, ug, vg, h1, h2)

        # Dimensions
        print('########## Dimensions ##########')
        print(f'u:\n  Shape: {u.shape} px: {px.shape}, Lu: {Lu.shape}, Cu: {Cu.shape} (expected: {(N1-1, N1)})\n')
        print(f'v:\n  Shape: {v.shape} py: {py.shape}, Lv: {Lv.shape}, Cv: {Cv.shape} (expected: {(N1, N1-1)})\n')
        print(f'p:\n  Shape: {p.shape}  div: {DIV.shape} (expected: {(N1, N1)})')

        # Grid positions

        print('\nDivergence (2*Yp):', np.max(np.abs(DIV - 2.0 * Yp)))
        print('\nPressure gradient px (2):', np.max(np.abs(px - 2.0)))
        print('\nPressure gradient py (3):', np.max(np.abs(py - 3.0)))

        # Inner data forr u and v (without effect from ghost_values)
        Xu_in, Yu_in = Xu[1:-1, :], Yu[1:-1, :]
        Xv_in, Yv_in = Xv[:, 1:-1], Yv[:, 1:-1]

        print('\nLaplacian Lu: (4):', np.max(np.abs(Lu[:, 1:-1] - 4.0)))
        print('\nLaplacian Lv: (2):', np.max(np.abs(Lv[1:-1, :] - 2.0)))

        Cu_exact = u[1:-1, :] * (2.0 * Xu_in) + (-2.0 * Xu_in * Yu_in + Yu_in**2) * (2.0 * Yu_in)
        Cv_exact = (Xv_in**2 + Yv_in**2) * (-2.0 * Yv_in) + v[:, 1:-1] * (-2.0 * Xv_in + 2.0 * Yv_in)

        print('\nConvection Cu:', np.max(np.abs(Cu[:, 1:-1] - Cu_exact[:, 1:-1])))
        print('\nConvektion Cv:', np.max(np.abs(Cv[1:-1, :] - Cv_exact[1:-1, :])))

    def mainA2():
        L = 1.0
        H = 1.0
        N1 = 5
        N2 = 5
        N = N1*N2
        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N2)

        # Building matrix A with LU-factorisation 
        A = Poisson_matrix(N1, N2, h1, h2, problem='cavity')
        lu_solver = spla.splu(A)
        #Using lambda (higher order) function to compute faster:
        solve_poisson = lambda rhs: lu_solver.solve(rhs)

        # Skapa ett slumpmässigt (icke-divergensfritt) hastighetsfält på inre punkter
        rng = np.random.default_rng(42)
        us = np.zeros((N1 + 1, N2))
        vs = np.zeros((N1, N2 + 1))
        us[1:-1, :] = rng.standard_normal((N1 - 1, N2))
        vs[:, 1:-1] = rng.standard_normal((N1, N2 - 1))
        p = np.zeros((N1, N2))

        # Kör ett projektionssteg (utan ta bort den tomma inre solve_possion först!)
        # Notera: Se till att ta bort 'def solve_possion(rhs):' inuti projection_step
        un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U=1.0, 
                                                        rho=1.0, nu=0.01, dt=0.01, 
                                                        solve_poisson=solve_poisson, problem='cavity'
        )

        phi = pn - p
        M = A.toarray()*h1**2
        fig, ax = plt.subplots(1,2,figsize=(6, 6),constrained_layout=True)
        ax[0].spy(M)

        ax[0].set_title('Nonzero entries (nnz) of Poission matrix')

        ax[1].imshow(M)
        for r, c in zip(*np.nonzero(M)):
            ax[1].text(c,r,f'{M[r,c]:g}',ha='center', va='center',fontsize=6)

        for t in np.arange(N1, N, N1)-0.5:
            ax[1].axhline(t,color='k', lw=0.6)
            ax[1].axvline(t, color='k', lw=0.6)

 
        ax[1].set_xlim(-0.5, N - 0.5)
        ax[1].set_ylim(N - 0.5, -0.5)
        ax[1].set_aspect('equal')
        ax[1].set_title('Entry values of Poisson matrix')
        ax[1].set_xticks(np.arange(0, N, N1))
        ax[1].set_yticks(np.arange(0, N, N1))
        ax[1].set_xlabel('column $k$')
        plt.show()

        print(f'Divergence before:  {np.max(np.abs(div_star)):.2e}')
        print(f'Divergence after: {np.max(np.abs(div_new)):.2e}')


    def mainA3():
        L = 1
        H = 1
        N1 = 10
        N2 = 10
        rho = 1
        U = 1.0
        problem = 'cavity'
        nu = 0.004

        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N2)
        p = np.zeros_like(Xp)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)

        dt = time_step(u, v, h1, h2, nu, C = 0.5)
        us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)
        # 3(a)
        print(f'Intermediate u*:{np.sum(us)}')
        print(f'Intermediate v*: {np.sum(vs)}')

        #3(b)
        A = Poisson_matrix(N1, N2, h1, h2, problem) 
        lu_solver = spla.splu(A)
        #Using lambda (higher order)function to compute faster:
        solve_poisson = lambda rhs: lu_solver.solve(rhs)
        un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem)

        phi = pn - p
        print(r"Poisson Solution $\phi$ =", phi)

        #3(c)
        print(r"Correct velocity $\mathbf{u}^{n+1}$ =", un)
        print(r"Correct velocity $\mathbf{v}^{n+1}$ =", vn)

        #3(d)
        print(r"Update the pressure$p^{n+1}$ =", pn)


    def mainA4():
        L = 1
        H = 1
        N1 = 8
        N2 = 8
        rho = 2
        U = 1.0
        problem = 'cavity'
        nu = 0.004

        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N2)
        p = np.zeros_like(Xp)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)

        dt = time_step(u, v, h1, h2, nu, C = 0.5)
        us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

        A = Poisson_matrix(N1, N2, h1, h2, problem) 
        lu_solver = spla.splu(A)
        solve_poisson = lambda rhs: lu_solver.solve(rhs)
        un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem)

        phi = pn - p

        ########## Residual ##########
        b = (rho/dt) * div_star
        rhs = b.flatten(order="F")
        phi_vec = solve_poisson(rhs)
        residual = rhs - A @ phi_vec
        res_max = np.max(np.abs(residual))       
        l2  = np.linalg.norm(residual)  

        print('########### Residual ###########')
        print(f'Infity-norm: {res_max}\nL2-norm: {l2}\n')


        print('########### Divergence ###########')
        print(f'Maximum divergence after projection: {np.max(np.abs(div_new))}')
        print(f'Maximum divergence before projection: {np.max(np.abs((div_star)))}\n')

        plt.show()

    
    while True:
        val = str(part)
        func = locals().get(f"mainA{val}")
        if callable(func):
            func()
        if part is not None:
            break

def mainB(part=None):
    def mainB1():
        L = 1
        H = 1
        N1 = 10
        N2 = 10
        rho = 1
        U = 1
        problem = 'cavity'
        nu = 0.004
        Re = U*L/nu

        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N2)
        p = np.zeros_like(Xp)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)

        dt = time_step(u, v, h1, h2, nu, C = 0.5)
        us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

        A = Poisson_matrix(N1, N2, h1, h2, problem) 
        lu_solver = spla.splu(A)
        solve_poisson = lambda rhs: lu_solver.solve(rhs)
        un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem)

        phi = pn - p

        uc = 0.5 * (un[:-1, :] + un[1:, :])
        vc = 0.5 * (vn[:, :-1] + vn[:, 1:])


        
    def mainB2():
        L = 1
        H = 1
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 1
        U = 1
        problem = 'cavity'
        nu = 0.004
        Re = U*L/nu
        N = [N1, N2, N3]
        fig1, ax1 = plt.subplots(1,len(N),figsize=(12, 8),constrained_layout=True)
        fig2, ax2 = plt.subplots(1,len(N),figsize=(12, 8),constrained_layout=True)

        for i, _ in enumerate(N):

            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)
            velocity_BC(u, v, H, U, problem, h1=h1, h2=h2)

            dt = time_step(u, v, h1, h2, nu, C = 0.5)
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

            A = Poisson_matrix(_, _, h1, h2, problem) 
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)

            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C=0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)
                un, vn, pn, div_star, div_new = projection_step(
                    us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem
                )
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn
        
            ######### Plot ##########

            uc = 0.5 * (u[:-1, :] + u[1:, :])
            vc = 0.5 * (v[:, :-1] + v[:, 1:])
            vel = np.sqrt(uc**2 + vc**2)
            strm = ax1[i].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=2)
            ax1[i].set_xlim(0,L)
            ax1[i].set_ylim(0,H)
            ax1[i].set_aspect('equal')
            ax1[i].set_title(f'Streamline with grid N: {_}x{_}')

            fig = ax2[i].pcolormesh(Xp, Yp, vel, cmap='turbo')
            fig2.colorbar(fig,ax=ax2[i], label=r"$|\mathbf{u}|$")
            stride = max(1, _ // 16)
            ax2[i].quiver(
                Xp[::stride, ::stride], Yp[::stride, ::stride],
                uc[::stride, ::stride], vc[::stride, ::stride],
                color='white'
            )
            ax2[i].set_xlim(0,L)
            ax2[i].set_ylim(0,H)
            ax2[i].set_aspect('equal')
            ax2[i].set_title(f'Velocity with grid N: {_}x{_}')

        plt.show()


    """
    def mainB3():
        L = 1
        H = 1
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 2
        U = 1
        problem = 'cavity'
        nu = 0.004
        Re = U*L/nu
        N = [N1, N2, N3]
        plt.figure()
        steads = []
        for i, _ in enumerate(N):

            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)

            dt = time_step(u, v, h1, h2, nu, C = 0.5)
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

            A = Poisson_matrix(_, _, h1, h2, problem) 
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)
            un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem)

            phi = pn - p
        
            ######### Plot ##########
            uc = un[:-_//2, :] + un[_//2:, :]
            vc = vn[:, :-_//2] + vn[:, _//2:]
            # vel = np.hypot(uc, vc)
            stead = uc-vc.T
            stead = np.sum(stead)
            steads.append(stead)

            print(f'Summation at grid N: {_} equals to: {np.sum(stead)}')
        plt.plot(N, steads)
        plt.xscale('log')
        plt.show()
        """
    def mainB3():
        L = 1.0
        H = 1.0
        rho = 2.0
        U = 1.0
        problem = 'cavity'
        nu = 0.004
        Re = U * L / nu 
        N1 = 16
        N2 = 32
        N3 = 64
        N = [N1, N2, N3]

        fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for _ in N:
            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)
            velocity_BC(u, v, H, U, problem, h1=h1, h2=h2)

            A = Poisson_matrix(_, _, h1, h2, problem)
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)

            # Time-march to steady state
            diff = 1.0
            its = 0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C=0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)
                un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, 
                                                                rho, nu, dt, solve_poisson, problem
                )
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn
                its += 1

            print(f"Grid {_}x{_}: in {its} iterations, |div(u)| = {np.max(np.abs(div_new)):.3e}")

            Yc = Yu[_//2, :]
            Uc = un[_//2, :]

            Xc = Xv[:, _//2]
            Vc = vn[:, _//2]

            ax[0].plot(Uc, Yc, label=f'Grid: {_}x{_}')
            ax[1].plot(Xc, Vc, label=f'Grid: {_}x{_}')

        ax[0].set_xlabel('$u(0.5, y)$')
        ax[0].set_ylabel('$y$')
        ax[0].set_title(f'Vertical Profile (Re = {Re:.0f})')
        ax[0].grid(True)
        ax[0].legend()

        ax[1].set_xlabel('$x$')
        ax[1].set_ylabel('$v(x, 0.5)$')
        ax[1].set_title(f'Horisontal Profile  (Re = {Re:.0f})')
        ax[1].grid(True)
        ax[1].legend()

        plt.show()



    def mainB9():
        L = 1
        H = 1
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 1
        U = 1
        problem = 'cavity'
        nu = 0.004
        Re = U * L / nu
        N = [N1, N2, N3]

        fig1, ax1 = plt.subplots(1, len(N), figsize=(14, 5), constrained_layout=True)
        fig2, ax2 = plt.subplots(
            1, len(N), figsize=(15, 5),
            subplot_kw={'projection': '3d'},
            constrained_layout=True
        )

        for i, _ in enumerate(N):
            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)
            velocity_BC(u, v, H, U, problem, h1=h1, h2=h2)

            A = Poisson_matrix(_, _, h1, h2, problem)
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)

            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C=0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)
                un, vn, pn, div_star, div_new = projection_step(
                    us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem
                )
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn

            ######### Plot ##########
            uc = 0.5 * (u[:-1, :] + u[1:, :])
            vc = 0.5 * (v[:, :-1] + v[:, 1:])
            vel = np.sqrt(uc**2 + vc**2)

            # 2D Streamlines
            ax1[i].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=2)
            ax1[i].set_xlim(0, L)
            ax1[i].set_ylim(0, H)
            ax1[i].set_aspect('equal')
            ax1[i].set_title(f'Streamlines ({_}x{_})')

            # 3D Surface where Z = |u|
            surf = ax2[i].plot_surface(
                Xp, Yp, vel, cmap='turbo', edgecolor='none', antialiased=True
            )
            fig2.colorbar(surf, ax=ax2[i], shrink=0.6, pad=0.1, label=r"$|\mathbf{u}|$")
            ax2[i].set_xlim(0, L)
            ax2[i].set_ylim(0, H)
            ax2[i].set_zlim(0, U)
            ax2[i].set_xlabel('$x$')
            ax2[i].set_ylabel('$y$')
            ax2[i].set_zlabel(r'$|\mathbf{u}|$')
            ax2[i].view_init(elev=30, azim=-125)
            ax2[i].set_title(f'3D Velocity ({_}x{_})')

        plt.show()


    def mainB7():
        N = 10
        Re = 250
        U = 1
        L = 1
        H = 1
        rho = 1
        tol=1e-5
        max_steps=20000
        nu = (U * L) / Re  # Re = U*L/nu -> nu = 0.004 for Re = 250

        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N, N)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)
        p = np.zeros_like(Xp)
        velocity_BC(u, v, H, U, problem="cavity")

        dt = time_step(u, v, h1, h2, nu, C=0.5)
        A = Poisson_matrix(N, N, h1, h2, problem="cavity")
        lu_solver = spla.splu(A)
        solve_poisson = lambda rhs: lu_solver.solve(rhs)

        for step in range(max_steps):
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem="cavity")
            un, vn, pn, _, _ = projection_step(
                us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem="cavity"
            )

            # Steady-state check
            diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
            u, v, p = un, vn, pn
            if diff < tol and step > 100:
                print(f"Grid {N}x{N} converged in {step} steps (t = {step * dt:.2f})")
                break

        # Interpolate velocities to cell centers (Xp, Yp)
        uc = 0.5 * (u[:-1, :] + u[1:, :])
        vc = 0.5 * (v[:, :-1] + v[:, 1:])
        speed = np.hypot(uc, vc)

        # Figure (a): Streamlines in a separate figure
        plt.figure(figsize=(6, 5))
        plt.streamplot(Xp.T, Yp.T, uc.T, vc.T, density=1.5)
        plt.xlim(0, L)
        plt.ylim(0, H)
        plt.gca().set_aspect("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Streamlines (Re = {Re}, Grid {N}x{N})")
        plt.show()

        # Figure (b): Velocity arrows on speed colormap in a separate figure
        plt.figure(figsize=(6, 5))
        pcm = plt.pcolormesh(Xp, Yp, speed, shading="auto", cmap="viridis")
        plt.colorbar(pcm, label=r"$|\mathbf{u}| = \sqrt{u^2 + v^2}$")
        stride = max(1, N // 16)  # Thin arrows on fine grids so they remain readable
        plt.quiver(
            Xp[::stride, ::stride], Yp[::stride, ::stride],
            uc[::stride, ::stride], vc[::stride, ::stride],
            color="white"
        )
        plt.xlim(0, L)
        plt.ylim(0, H)
        plt.gca().set_aspect("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title(f"Velocity Field & Magnitude (Re = {Re}, Grid {N}x{N})")
        plt.show()

        # Run for two grid resolutions:
        mainB7(N=32, Re=250)
        mainB7(N=64, Re=250)


    while True:
        val = str(part)
        func = locals().get(f"mainB{val}")
        if callable(func):
            func()
        if part is not None:
            break

def mainC(part=None):

    def mainC1():
        #Matematically in Latex
        pass

    def mainC2():
        L = 4
        H = 1
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 1
        U = 1
        problem = 'channel'
        nu = 0.01

        N = [N1, N2, N3]
        fig1, ax1 = plt.subplots(len(N),1,figsize=(12, 8),constrained_layout=True)
        fig2, ax2 = plt.subplots(len(N),1,figsize=(12, 8),constrained_layout=True)
        fig3, ax3 = plt.subplots(1,len(N), figsize=(12,8),constrained_layout=True)
        loc = [0.25*L, 0.5*L, 0.75*L]
        l2 = []
        linf= []

        for i, _ in enumerate(N):

            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, L*_, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)
            velocity_BC(u, v, H, U, problem, h1=h1, h2=h2)

            dt = time_step(u, v, h1, h2, nu, C = 0.5)
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

            A = Poisson_matrix(L*_, _, h1, h2, problem) 
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)
            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C=0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)
                un, vn, pn, div_star, div_new = projection_step(
                    us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem
                )
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn


            ########## Poiseuille Profile & Error Norms ##########
            yj = Yu[0, :]
            uex = 4 * U * (yj / H) * (1 - yj / H)  

            ########## Global discrete L2 and L_inf ##########
            Uex= 4 * U * (Yu / H) * (1 - Yu / H)
            efield = np.abs(un - Uex)
            el2 = np.sqrt(np.sum(efield**2) * h1 * h2)
            elinf = np.max(efield)
            l2.append(el2)
            linf.append(elinf)

            ########## Mass Conservation ##########
            Qin = np.sum(un[0, :]) * h2
            Qout = np.sum(un[-1, :]) * h2
            netflux = np.abs(Qout - Qin)
            maxdiv = np.max(np.abs(div_new))

            print(f"\n####### Grid {L*_}x{_} #######\nStepsize={h2:.4f}\nL2 error={el2:.3e}\nMax error={elinf:.3e}"
                  f"\nInflow={Qin:.6f}\nOutflow={Qout:.6f}\nNet-flux={netflux:.3e}\nMax|div|={maxdiv:.3e}")

            

            ########## Plot Cross-Sections ##########
            for j, pos in enumerate(loc):
                idx = int(round(pos / h1))
                ax3[j].plot(un[idx, :], yj, marker='o', label=f'{L*_}x{_}')

                if i == len(N) - 1:
                    ax3[j].plot(4.0 * U * (yj / H) * (1.0 - yj / H), yj,'--', label='Poiseuille')
                    ax3[j].set_title(f'Cross-section $x = {pos}$')
                    ax3[j].set_xlabel('$u(x, y)$')
                    ax3[j].set_ylabel('$y$')
                    ax3[j].grid(True)
                    ax3[j].legend()


        
            ######### Plot ##########
            uc = 0.5 * (un[:-1, :] + un[1:, :])
            vc = 0.5 * (vn[:, :-1] + vn[:, 1:])
            vel = np.sqrt(uc**2 + vc**2)
            print(f'Maximum velocity: {np.max(vel)}\n')
            strm = ax1[i].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=1.5)
            ax1[i].set_xlim(0,L)
            ax1[i].set_ylim(0,H)
            ax2[i].set_aspect('equal')
            ax1[i].set_title(f'Streamline with grid N: {L*_}x{_}')

            fig = ax2[i].pcolormesh(Xp, Yp, vel, cmap='turbo')
            fig2.colorbar(fig,ax=ax2[i], label=r"$|\mathbf{u}|$")
            stride = max(1, _ // 16)
            ax2[i].quiver(
                Xp[::stride, ::stride], Yp[::stride, ::stride],
                uc[::stride, ::stride], vc[::stride, ::stride],
                color='white'
            )
            ax2[i].set_xlim(0,L)
            ax2[i].set_ylim(0,H)
            ax2[i].set_aspect('equal')
            ax2[i].set_title(f'Velocity with grid N: {_}')

        plt.show()



    def mainC3():
        pass

    while True:
        val = str(part)
        func = locals().get(f"mainC{val}")
        if callable(func):
            func()
        if part is not None:
            break

def mainD(part=None):
    def mainD1():
        L = 6
        H = 1
        Ls = 1
        Hs = 0.5
        N1 = 10
        N2 = 10
        rho = 2
        
        U = 1
        problem = 'backward-facing'
        nu = 0.01
        Re = Uref*Lref/nu

        h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, N1, N2)
        p = np.zeros_like(Xp)
        u = np.zeros_like(Xu)
        v = np.zeros_like(Xv)

        dt = time_step(u, v, h1, h2, nu, C = 0.5)
        us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem)

        A = Poisson_matrix(N1, N2, h1, h2, problem, Ls, Hs) 
        lu_solver = spla.splu(A)
        solve_poisson = lambda rhs: lu_solver.solve(rhs)
        un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem)

        phi = pn - p

        uc = 0.5 * (un[:-1, :] + un[1:, :])
        vc = 0.5 * (vn[:, :-1] + vn[:, 1:])


    def mainD2():
        L = 8
        H = 1
        Ls = 1
        Hs = 0.5
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 1
        U = 1
        problem = 'backward-facing'
        nu = 0.01
        Re = U*L/nu
        N = [N1, N2, N3]
        fig1, ax1 = plt.subplots(len(N),1,figsize=(12, 8),constrained_layout=True)
        fig2, ax2 = plt.subplots(len(N),1,figsize=(12, 8),constrained_layout=True)

        for i, _ in enumerate(N):

            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, L*_, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)

            dt = time_step(u, v, h1, h2, nu, C = 0.5)
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=Ls, Hs=Hs)

            A = Poisson_matrix(L*_, _, h1, h2, problem, Ls=Ls, Hs=Hs) 
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)
            un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, 
                                                            rho, nu, dt, solve_poisson, 
                                                            problem, Ls=Ls, Hs=Hs)

            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C = 0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=Ls, Hs=Hs)
                un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, 
                                                                            rho, nu, dt, solve_poisson, 
                                                                            problem, Ls=Ls, Hs=Hs)
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn
        
            ######### Plot ##########
            uc = 0.5 * (un[:-1, :] + un[1:, :])
            vc = 0.5 * (vn[:, :-1] + vn[:, 1:])
            vel = np.sqrt(uc**2 + vc**2)
            strm = ax1[i].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=2)
            ax1[i].add_patch(Patch.Rectangle((0, 0), Ls, Hs, facecolor='white', edgecolor='black', zorder=10))
            ax1[i].set_xlim(0,L)
            ax1[i].set_ylim(0,H)
            ax2[i].set_aspect('equal')
            ax1[i].set_title(f'Streamline with grid N: {L*_}x{_}')

            fig = ax2[i].pcolormesh(Xp, Yp, vel, cmap='turbo')
            fig2.colorbar(fig,ax=ax2[i], label=r"$|\mathbf{u}|$")
            stride = max(1, _ // 16)
            ax2[i].quiver(
                Xp[::stride, ::stride], Yp[::stride, ::stride],
                uc[::stride, ::stride], vc[::stride, ::stride],
                color='white'
            )
            ax2[i].add_patch(Patch.Rectangle((0, 0), Ls, Hs, facecolor='white', edgecolor='black', zorder=10))
            ax2[i].set_xlim(0,L)
            ax2[i].set_ylim(0,H)
            ax2[i].set_aspect('equal')
            ax2[i].set_title(f'Velocity with grid N: {L*_}x{_}')

        plt.show()


    def mainD7():
        L = 6
        H = 1
        Ls = 1
        Hs = 0.5
        N1 = 16
        N2 = 32
        N3 = 64
        rho = 1
        U = 1
        problem = 'backward-facing'
        nu = 0.01
        Re = U * L / nu
        N = [N1, N2, N3]
     

        fig1, ax1 = plt.subplots(len(N), 1, figsize=(12, 8), constrained_layout=True)
        fig2, ax2 = plt.subplots(1, 
            len(N), figsize=(12, 12),
            subplot_kw={'projection': '3d'},
            constrained_layout=True
        )

        for i, _ in enumerate(N):
            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, L * _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)
            velocity_BC(u, v, H, U, problem, h1=h1, h2=h2, Ls=Ls, Hs=Hs)

            A = Poisson_matrix(L * _, _, h1, h2, problem, Ls=Ls, Hs=Hs)
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)

            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C=0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=Ls, Hs=Hs)
                un, vn, pn, div_star, div_new = projection_step(
                    us, vs, p, h1, h2, H, U, rho, nu, dt, solve_poisson, problem, Ls=Ls, Hs=Hs
                )
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn

            ######### Plot ##########
            uc = 0.5 * (un[:-1, :] + un[1:, :])
            vc = 0.5 * (vn[:, :-1] + vn[:, 1:])
            vel = np.sqrt(uc**2 + vc**2)

            # 2D Streamlines
            ax1[i].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=2)
            ax1[i].add_patch(Patch.Rectangle((0, 0), Ls, Hs, facecolor='white', edgecolor='black', zorder=10))
            ax1[i].set_xlim(0, L)
            ax1[i].set_ylim(0, H)
            ax1[i].set_aspect('equal')
            ax1[i].set_title(f'Streamline with grid N: {L * _}x{_}')

            # Mask solid step with NaN so the 3D surface cuts cleanly around the step
            vel_3d = vel.copy()
            step_mask = (Xp <= Ls) & (Yp <= Hs)
            vel_3d[step_mask] = np.nan

            # 3D Surface where Z = |u|
            surf = ax2[i].plot_surface(
                Xp, Yp, vel_3d, cmap='turbo', edgecolor='none', antialiased=True
            )
            fig2.colorbar(surf, ax=ax2[i], shrink=0.6, pad=0.08, label=r"$|\mathbf{u}|$")
            ax2[i].set_xlim(0, L)
            ax2[i].set_ylim(0, H)
            ax2[i].set_zlim(0, U)
            ax2[i].set_xlabel('$x$')
            ax2[i].set_ylabel('$y$')
            ax2[i].set_zlabel(r'$|\mathbf{u}|$')
            ax2[i].set_box_aspect((L, 2 * H, 1.5))  # Stretches x-axis so the 8x1 channel isn't squished
            ax2[i].view_init(elev=28, azim=-115)
            ax2[i].set_title(f'3D Velocity with grid N: {L * _}x{_}')

        plt.show()


    
    def mainD3():
        L = 6
        H = 1
        Ls = 1
        Hs = 0.5
        N1 = 16
        N2 = 32
        N3 = 128
        rho = 1
        U = 1
        problem = 'backward-facing'
        nu = 0.01
        Re = U*L/nu
        N = [N1, N2, N3]

        for i, _ in enumerate(N):

            h1, h2, Xp, Yp, Xu, Yu, Xv, Yv = MAC_grid(L, H, _, _)
            p = np.zeros_like(Xp)
            u = np.zeros_like(Xu)
            v = np.zeros_like(Xv)

            dt = time_step(u, v, h1, h2, nu, C = 0.5)
            us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=Ls, Hs=Hs)

            A = Poisson_matrix(_, _, h1, h2, problem, Ls=Ls, Hs=Hs) 
            lu_solver = spla.splu(A)
            solve_poisson = lambda rhs: lu_solver.solve(rhs)
            un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, 
                                                            rho, nu, dt, solve_poisson, 
                                                            problem, Ls=Ls, Hs=Hs)

            diff = 1.0
            while diff > 1e-5:
                dt = time_step(u, v, h1, h2, nu, C = 0.5)
                us, vs = prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem, Ls=Ls, Hs=Hs)
                un, vn, pn, div_star, div_new = projection_step(us, vs, p, h1, h2, H, U, 
                                                                            rho, nu, dt, solve_poisson, 
                                                                            problem, Ls=Ls, Hs=Hs)
                diff = max(np.max(np.abs(un - u)), np.max(np.abs(vn - v))) / dt
                u, v, p = un, vn, pn

            print(f'\n####### For grid with size: {_} #######')
            In = np.sum(un[0, :]) * h2
            print(f'Total inflow: {In}')
            Out = np.sum(un[-1, :]) * h2
            print(f'Total outflow: {Out}')
            Net = np.abs(Out - In)
            print(f'Net-flow: {Net}')

            print(f'Maximum divergance is: {np.max(np.abs(div_new))}')

            # 3. Reattachment Distance (downstream of step x > Ls)
            i_s = int(round(Ls / h1))
            wall = un[i_s:, 0]            # Streamwise velocity in the first cell row above bottom wall (y = h2/2)
            x_u = np.linspace(Ls, L, un.shape[0] - i_s)

            # Find first sign change from negative (recirculation) to positive (forward flow)
            sign = np.where((wall[:-1] < 0) & (wall[1:] >= 0))[0]
            if len(sign) > 0:
                idx = sign[0]
                # Linear interpolation between x_u[idx] and x_u[idx + 1] where u_wall == 0
                xre = x_u[idx] - wall[idx] * (x_u[idx+1] - x_u[idx])/(wall[idx+1] - wall[idx])
                redi = xre - Ls  
            else:
                xre = np.nan
                redi = np.nan
            print(f' {xre}')
            print(f'{redi}\n')
     


        
        

    while True:
        val = str(part)
        func = locals().get(f"mainD{val}")
        if callable(func):
            func()
        if part is not None:
            break



def appendix():
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    # Poisson solution phi
    fig0 = axes[0, 0].pcolormesh(Xp, Yp, phi, cmap="RdBu_r")
    fig.colorbar(fig0, ax=axes[0, 0])
    axes[0, 0].set_title(r"Poisson Solution $\phi$")


    # Velocity streamlines + magnitude
    fig1 = axes[0, 1].pcolormesh(Xp, Yp, np.hypot(uc, vc), cmap="viridis")
    axes[0, 1].streamplot(Xp.T, Yp.T, uc.T, vc.T, density=1)
    fig.colorbar(fig1, ax=axes[0, 1])
    axes[0, 1].set_title('Streamlines & Speed')
    axes[0, 1].set_xlim(0, L)
    axes[0, 1].set_ylim(0, H)
    

    ########## Divergence ##########
    vlim = max(np.max(np.abs(div_star)), np.max(np.abs(div_new)))

    # Divergence before projection
    # fig2 = axes[1, 0].pcolormesh(Xp, Yp, div_star, cmap='coolwarm',vmin=-vlim, vmax=vlim)
    fig2 = axes[1, 0].pcolormesh(Xp, Yp, div_star, cmap='coolwarm')
    fig.colorbar(fig2, ax=axes[1, 0])
    axes[1, 0].set_title(r'Divergence Before ($\nabla \cdot \mathbf{u}^*$)')

    # Divergence after projection
    # fig3 = axes[1, 1].pcolormesh(Xp, Yp, div_new, cmap='coolwarm',vmin=-vlim, vmax=vlim)
    fig3 = axes[1, 1].pcolormesh(Xp, Yp, div_new, cmap='coolwarm')
    fig.colorbar(fig3, ax=axes[1, 1])
    axes[1, 1].set_title(r'Divergence After ($\nabla \cdot \mathbf{u}^{n+1}$)')
    """


    ######## 3D ###########
    """
    phi = pn - p

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(Xp, Yp, phi, cmap="RdBu_r", edgecolor="none", alpha=0.9)
    ax.contourf(Xp, Yp, phi, zdir="z", offset=np.min(phi) - 0.1 * np.ptp(phi), cmap="RdBu_r", alpha=0.5)

    fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1, label=r"$\phi$")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel(r"$\phi$")
    ax.set_title(r"3D Surface of Poisson Solution $\phi(x, y)$")
    plt.tight_layout()
    plt.show()
    """
  


    



if __name__ == "__main__":
    # mainA(3)

    # mainB(9)
    mainC(2)
    # mainD(7)

