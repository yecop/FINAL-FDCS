














import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp




SEED = 1234
torch.set_default_dtype(torch.float64)
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
os.makedirs("figs", exist_ok=True)
os.makedirs("resultados", exist_ok=True)






P = dict(
    r=1.0,
    K=7.0,
    a=0.5,
    h=0.4,
    e=0.5,
    m=0.4,
)
X0 = np.array([6.0, 1.0])
T = 80.0
STATE_NAMES = ["x: pulgones [cientos/planta]", "y: mariquitas [ind/planta]"]
STATE_SHORT = ["x", "y"]


def f_numpy(t, s):
    x, y = s
    r, K, a, h, e, m = (P[k] for k in "rKahem")
    g = a * x * y / (1.0 + a * h * x)
    return [r * x * (1.0 - x / K) - g, e * g - m * y]


def f_torch(t, s):
    """Mismo campo vectorial en PyTorch (para el residuo de la PINN)."""
    x, y = s[:, 0:1], s[:, 1:2]
    r, K, a, h, e, m = (P[k] for k in "rKahem")
    g = a * x * y / (1.0 + a * h * x)
    return torch.cat([r * x * (1.0 - x / K) - g, e * g - m * y], dim=1)


def equilibrio_y_jacobiano():
    r, K, a, h, e, m = (P[k] for k in "rKahem")
    xs = m / (a * (e - m * h))
    ys = r * (1 - xs / K) * (1 + a * h * xs) / a
    J = np.zeros((2, 2))
    eps = 1e-7
    for j in range(2):
        d = np.zeros(2); d[j] = eps
        J[:, j] = (np.array(f_numpy(0, np.array([xs, ys]) + d))
                   - np.array(f_numpy(0, np.array([xs, ys]) - d))) / (2 * eps)
    return np.array([xs, ys]), J, np.linalg.eigvals(J)





sol = solve_ivp(f_numpy, (0.0, T), X0, method="RK45",
                rtol=1e-8, atol=1e-10, dense_output=True)


def x_ref(t):
    return sol.sol(np.asarray(t)).T            # (len(t), 2)


t_dense = np.linspace(0.0, T, 4001)
X_dense = x_ref(t_dense)
A = X_dense.max(axis=0) - X_dense.min(axis=0)    # amplitud A_k en [0, T]
C = 0.5 * (X_dense.max(axis=0) + X_dense.min(axis=0))  # centro para escalar


def generar_datos(N, seed=SEED):
    """N instantes equiespaciados en [0, T/2] con ruido N(0, (0.02 A_k)^2)."""
    rng = np.random.default_rng(seed + N)
    t_obs = np.linspace(0.0, T / 2, N)
    x_obs = x_ref(t_obs) + rng.normal(0.0, 0.02 * A, size=(N, 2))
    return t_obs, x_obs




A_t = torch.tensor(A)
C_t = torch.tensor(C)


def to_z(x):
    return (torch.as_tensor(x) - C_t) / A_t


def to_x(z):
    return C_t + A_t * z





class MLP(nn.Module):
    def __init__(self, width=64, depth=4):
        super().__init__()
        layers, d_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 2))
        self.net = nn.Sequential(*layers)
        for mod in self.net:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(self, tau):
        return self.net(2.0 * tau - 1.0)       # entrada en [-1, 1], salida z



HP = dict(width=64, depth=4, lr=2e-3, epochs=10000, lr_decay_every=4000,
          lr_decay=0.3, lbfgs_iters=3000, lambda0=10.0, lambdaf=10.0, M=400)


def entrenar(t_obs, x_obs, modelo="NN", colocacion="global", verbose=True):
    """Entrena una red. modelo in {'NN','PINN'}; colocacion in {'global','local'}."""
    torch.manual_seed(SEED)                    # misma inicializacion siempre
    net = MLP(HP["width"], HP["depth"])
    opt = torch.optim.Adam(net.parameters(), lr=HP["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, HP["lr_decay_every"], HP["lr_decay"])

    tau_obs = torch.tensor(t_obs / T).reshape(-1, 1)
    z_obs = to_z(x_obs)
    tau0 = torch.zeros(1, 1)
    z0 = to_z(X0).reshape(1, 2)


    t_max = T if colocacion == "global" else T / 2
    tau_col = torch.linspace(0.0, t_max / T, HP["M"]).reshape(-1, 1)
    tau_col.requires_grad_(True)

    def perdida():
        # --- perdida de datos + condicion inicial (ecuacion 3) ---
        L_data = ((net(tau_obs) - z_obs) ** 2).sum(dim=1).mean()
        L_ic = ((net(tau0) - z0) ** 2).sum()
        loss = L_data + HP["lambda0"] * L_ic
        # --- residuo fisico con diferenciacion automatica (ecuacion 4) ---
        if modelo == "PINN":
            z = net(tau_col)
            dz = torch.cat([torch.autograd.grad(z[:, k].sum(), tau_col,
                                                create_graph=True)[0]
                            for k in range(2)], dim=1) / T     # dz/dt [1/dia]
            rhs = f_torch(tau_col * T, to_x(z)) / A_t          # f(x)/A [1/dia]
            L_f = ((dz - rhs) ** 2).sum(dim=1).mean()
            loss = loss + HP["lambdaf"] * L_f
        return loss

    hist = []
    t_start = time.perf_counter()

    for ep in range(HP["epochs"]):
        opt.zero_grad()
        loss = perdida()
        loss.backward()
        opt.step()
        sched.step()
        if ep % 1000 == 0:
            hist.append((ep, loss.item()))
            if verbose:
                print(f"   [{modelo}-{colocacion}] Adam {ep:5d}  perdida {loss.item():.3e}")

    lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=HP["lbfgs_iters"],
                              history_size=50, tolerance_grad=1e-12,
                              tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = perdida()
        loss.backward()
        return loss
    lbfgs.step(closure)
    hist.append((HP["epochs"] + HP["lbfgs_iters"], perdida().item()))
    if verbose:
        print(f"   [{modelo}-{colocacion}] final  perdida {hist[-1][1]:.3e}")
    t_train = time.perf_counter() - t_start
    return net, t_train, hist


def predecir(net, t):
    with torch.no_grad():
        z = net(torch.tensor(np.asarray(t) / T).reshape(-1, 1))
    return to_x(z).numpy()


def error_norm(net, t_a, t_b, L=1000, incluir_a=True):
    """Ecuacion (5): RMSE / A_k en L puntos equiespaciados del intervalo."""
    t = np.linspace(t_a, t_b, L + (0 if incluir_a else 1))
    if not incluir_a:
        t = t[1:]
    err = predecir(net, t) - x_ref(t)
    return np.sqrt((err ** 2).mean(axis=0)) / A


def errores_zonas(net):
    return dict(interp=error_norm(net, 0.0, T / 2).tolist(),
                extrap=error_norm(net, T / 2, T, incluir_a=False).tolist())





def parte1():
    xeq, J, ev = equilibrio_y_jacobiano()
    print("=== Parte 1 ===")
    print("Parametros:", P, " x0 =", X0, " T =", T)
    print("Equilibrio de coexistencia:", np.round(xeq, 4))
    print("Autovalores del jacobiano:", np.round(ev, 4))
    print(f"Periodo de oscilacion ~ {2*np.pi/abs(ev[0].imag):.2f} d, "
          f"tiempo de decaimiento 1/|Re| ~ {1/abs(ev[0].real):.2f} d")
    print("Amplitudes A_k:", np.round(A, 4))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, c in zip(range(2), ["tab:green", "tab:red"]):
        ax[0].plot(t_dense, X_dense[:, k], c, label=STATE_NAMES[k])
        ax[0].axhline(xeq[k], color=c, ls=":", lw=0.8)
    ax[0].axvline(T / 2, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("t [días]"); ax[0].set_ylabel("población")
    ax[0].legend(fontsize=8); ax[0].set_title("Solución de referencia")
    ax[1].plot(X_dense[:, 0], X_dense[:, 1], "k", lw=1)
    ax[1].plot(*X0, "go", label="$x_0$"); ax[1].plot(*xeq, "r*", ms=10, label="equilibrio")
    ax[1].set_xlabel("x [cientos de pulgones/planta]")
    ax[1].set_ylabel("y [mariquitas/planta]")
    ax[1].legend(fontsize=8); ax[1].set_title("Plano de fase")
    fig.tight_layout(); fig.savefig("figs/fig1_referencia.png", dpi=200); plt.close(fig)
    return dict(equilibrio=xeq.tolist(), autovalores=[str(v) for v in ev],
                amplitudes=A.tolist())





def fig_predicciones(modelos, t_obs, x_obs, nombre):
    t = np.linspace(0, T, 1000)
    Xr = x_ref(t)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    estilos = {"NN": ("tab:blue", "--"), "PINN": ("tab:orange", "-"),
               "PINN-local": ("tab:purple", "-.")}
    for k in range(2):
        ax[k].plot(t, Xr[:, k], "k", lw=2, alpha=0.35, label="referencia")
        for nom, net in modelos.items():
            c, ls = estilos[nom]
            ax[k].plot(t, predecir(net, t)[:, k], color=c, ls=ls, lw=1.4, label=nom)
        ax[k].plot(t_obs, x_obs[:, k], "ko", ms=3.5, label="datos")
        ax[k].axvline(T / 2, color="gray", ls=":", lw=1)
        ax[k].set_xlabel("t [días]"); ax[k].set_ylabel(STATE_NAMES[k])
    ax[0].legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(f"figs/{nombre}.png", dpi=200); plt.close(fig)


def main():
    t_global = time.perf_counter()
    res = {"parametros": P, "x0": X0.tolist(), "T": T, "hiperparametros": HP}
    res["parte1"] = parte1()


    print("\n=== Parte 2: cantidad de datos ===")
    res["datos"] = {}
    redes_N20 = {}
    datos_N20 = None
    for N in [5, 10, 20, 50]:
        t_obs, x_obs = generar_datos(N)
        res["datos"][N] = {}
        for modelo in ["NN", "PINN"]:
            print(f"-> N = {N}, {modelo}")
            net, tt, _ = entrenar(t_obs, x_obs, modelo, verbose=False)
            e = errores_zonas(net)
            e["tiempo_s"] = tt
            res["datos"][N][modelo] = e
            print(f"   interp {np.round(e['interp'], 4)}  extrap {np.round(e['extrap'], 4)}"
                  f"  t = {tt:.1f} s")
            if N == 20:
                redes_N20[modelo] = net
                datos_N20 = (t_obs, x_obs)

    # ---- Experimento 3: papel de la colocacion ----
    print("\n=== Parte 2: colocacion restringida a [0, T/2] ===")
    t_obs, x_obs = datos_N20
    net, tt, _ = entrenar(t_obs, x_obs, "PINN", colocacion="local", verbose=False)
    e = errores_zonas(net); e["tiempo_s"] = tt
    res["colocacion_local"] = e
    redes_N20["PINN-local"] = net
    print(f"   interp {np.round(e['interp'], 4)}  extrap {np.round(e['extrap'], 4)}  t = {tt:.1f} s")

    fig_predicciones({"NN": redes_N20["NN"], "PINN": redes_N20["PINN"]},
                     t_obs, x_obs, "fig2_predicciones_N20")
    fig_predicciones(redes_N20, t_obs, x_obs, "fig3_colocacion")

    # ---- Experimento 4: horizonte de prediccion ----
    print("\n=== Parte 2: horizonte de prediccion (N = 20) ===")
    res["horizonte"] = {}
    for nomH, H in [("T/8", T / 8), ("T/4", T / 4), ("T/2", T / 2)]:
        res["horizonte"][nomH] = {}
        for nom, net in redes_N20.items():
            eh = error_norm(net, T / 2, T / 2 + H, incluir_a=False).tolist()
            res["horizonte"][nomH][nom] = eh
            print(f"   H = {nomH:4s} {nom:10s} eps = {np.round(eh, 4)}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    Hs = [T / 8, T / 4, T / 2]
    for nom, c, mk in [("NN", "tab:blue", "s"), ("PINN", "tab:orange", "o"),
                       ("PINN-local", "tab:purple", "^")]:
        for k in range(2):
            ax[k].semilogy(Hs, [res["horizonte"][h][nom][k] for h in ["T/8", "T/4", "T/2"]],
                           color=c, marker=mk, label=nom)
    for k in range(2):
        ax[k].set_xlabel("H [días]"); ax[k].set_xticks(Hs)
        ax[k].set_ylabel(rf"$\varepsilon_{STATE_SHORT[k]}$ en $(T/2, T/2+H]$ [-]")
        ax[k].grid(alpha=0.3, which="both")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("figs/fig4_horizonte.png", dpi=200); plt.close(fig)

    res["tiempo_total_s"] = time.perf_counter() - t_global
    with open("resultados/resultados.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    escribir_tablas(res)
    print(f"\nTiempo total: {res['tiempo_total_s']:.1f} s")


def escribir_tablas(res):
    L = ["| N | Modelo | eps_x interp | eps_y interp | eps_x extrap | eps_y extrap | t [s] |",
         "|---|---|---|---|---|---|---|"]
    for N, d in res["datos"].items():
        for mod, e in d.items():
            L.append(f"| {N} | {mod} | {e['interp'][0]:.4f} | {e['interp'][1]:.4f} | "
                     f"{e['extrap'][0]:.4f} | {e['extrap'][1]:.4f} | {e['tiempo_s']:.1f} |")
    e = res["colocacion_local"]
    L.append(f"| 20 | PINN-local | {e['interp'][0]:.4f} | {e['interp'][1]:.4f} | "
             f"{e['extrap'][0]:.4f} | {e['extrap'][1]:.4f} | {e['tiempo_s']:.1f} |")
    L += ["", "| H | Modelo | eps_x | eps_y |", "|---|---|---|---|"]
    for h, d in res["horizonte"].items():
        for mod, e in d.items():
            L.append(f"| {h} | {mod} | {e[0]:.4f} | {e[1]:.4f} |")
    with open("resultados/tablas.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def barrido_lambdaf(valores=(1.0, 10.0, 100.0)):
    """Barrido auxiliar usado para escoger lambda_f (N = 20, colocacion global)."""
    t_obs, x_obs = generar_datos(20)
    original = HP["lambdaf"]
    salida = {}
    for lf in valores:
        HP["lambdaf"] = lf
        net, tt, _ = entrenar(t_obs, x_obs, "PINN", verbose=False)
        salida[lf] = errores_zonas(net)
        print(f"lambda_f = {lf:6.1f}  interp {np.round(salida[lf]['interp'], 4)}"
              f"  extrap {np.round(salida[lf]['extrap'], 4)}")
    HP["lambdaf"] = original
    with open("resultados/barrido_lambdaf.json", "w", encoding="utf-8") as fh:
        json.dump(salida, fh, indent=2)


if __name__ == "__main__":
    import sys
    if "--barrido" in sys.argv:
        barrido_lambdaf()
    else:
        main()
