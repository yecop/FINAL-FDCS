# PINN frente a NN convencional: sistema depredador–presa (pulgones y mariquitas)

Proyecto final de Fundamentos de Ciencias de Sistemas.

Se predice la evolución de un sistema depredador–presa con respuesta funcional de Holling tipo II
(modelo de Rosenzweig–MacArthur) a partir de pocas observaciones con ruido, comparando una red
neuronal convencional (NN) con una red neuronal informada por la física (PINN).

## Requisitos

- Python 3.10 o superior
- `pip install -r requirements.txt`

## Ejecución

```bash
python pinn_vs_nn.py            # todos los experimentos del reporte (~10-15 min en CPU)
python pinn_vs_nn.py --barrido  # barrido auxiliar de lambda_f (1, 10, 100)
```

La semilla es fija (`SEED = 1234`), por lo que los resultados se reproducen exactamente
(en la misma máquina y versión de PyTorch).

## Salidas

| Archivo | Contenido |
|---|---|
| `figs/fig1_referencia.png` | Solución de referencia en el tiempo y plano de fase |
| `figs/fig2_predicciones_N20.png` | Predicciones de NN y PINN con N = 20 |
| `figs/fig3_colocacion.png` | NN, PINN global y PINN con colocación en [0, T/2] |
| `figs/fig4_horizonte.png` | Error frente al horizonte de predicción H |
| `resultados/resultados.json` | Todos los errores y tiempos de entrenamiento |
| `resultados/tablas.md` | Tablas de errores en formato Markdown |

## Estructura del código (`pinn_vs_nn.py`)

1. **Sistema dinámico**: parámetros, condición inicial, `f_numpy` (para el integrador) y `f_torch` (para el residuo).
2. **Datos**: solución de referencia con RK45 (`rtol = 1e-8`) y `generar_datos(N)` con ruido gaussiano de desviación 0,02·A_k.
3. **Red**: `MLP` de 4 capas ocultas × 64 neuronas, `tanh`, inicialización Xavier.
4. **Entrenamiento**: `entrenar(...)` con la pérdida de datos + condición inicial y, para la PINN, el residuo calculado con `torch.autograd.grad`. Adam (10 000 épocas) + L-BFGS (3 000 iteraciones), idéntico para ambas redes.
5. **Métrica**: `error_norm(...)`, RMSE normalizado por la amplitud en 1000 puntos.
6. **Experimentos**: cantidad de datos, papel de la colocación y horizonte de predicción.
