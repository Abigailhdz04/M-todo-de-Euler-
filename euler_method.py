import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

# ============================================================
# MÉTODO DE EULER
# ============================================================
def metodo_euler(f, y0, t0, tn, h):
    t = np.arange(t0, tn + h*1e-10, h)
    y = np.zeros(len(t))
    y[0] = y0

    for i in range(1, len(t)):
        y[i] = y[i-1] + h * f(t[i-1], y[i-1])

    return t, y


# ============================================================
# DEFINICIÓN DE EDOs Y SOLUCIONES EXACTAS
# ============================================================

# Problema A
def f_a(t, y): return y - t
def exacta_a(t): return t + 1 + np.exp(t)

# Problema B
def f_b(t, y): return -0.5 * y
def exacta_b(t): return 10 * np.exp(-0.5 * t)

# Problema C
def f_c(t, y): return 0.1 * y * (1 - y/100)
def exacta_c(t): return 100 / (1 + 9*np.exp(-0.1*t))

# Problema D
def f_d(t, y): return np.sin(t) - y
def exacta_d(t): return 0.5*(np.sin(t) - np.cos(t) + np.exp(-t))

# Problema E
def f_e(t, y): return y/t + t**2 * y**2
def exacta_e(t): return t / (1 - t**3)


# ============================================================
# GENERAR TABLA COMPLETA Y GUARDARLA (5 DECIMALES)
# ============================================================
def generar_tabla(t, y_num, exacta_func, nombre_archivo):

    y_exact = exacta_func(t)
    error_abs = np.abs(y_exact - y_num)

    with np.errstate(divide='ignore', invalid='ignore'):
        error_rel = np.where(np.abs(y_exact) > 1e-12,
                             error_abs / np.abs(y_exact),
                             np.nan)

    df = pd.DataFrame({
        "i": np.arange(len(t)),
        "t_i": t,
        "y_num": y_num,
        "y_exact": y_exact,
        "Error Absoluto": error_abs,
        "Error Relativo": error_rel
    })

    # 🔥 REDONDEAR A 5 DECIMALES
    df = df.round(5)

    # 🔥 GUARDAR CON FORMATO DE 5 DECIMALES
    df.to_csv(nombre_archivo, index=False, float_format="%.5f")

    print(f"Tabla guardada en: {nombre_archivo}")
    print(df.head(10).to_string(index=False))

    return df


# ============================================================
# GRAFICAR SOLUCIÓN NUMÉRICA VS EXACTA
# ============================================================
def graficar(t, y_num, exacta_func, titulo, archivo_salida, h):

    t_fine = np.linspace(t[0], t[-1], 1000)
    y_fine = exacta_func(t_fine)

    plt.figure(figsize=(8,5))
    plt.plot(t_fine, y_fine, 'b-', linewidth=2, label='Solución Analítica')
    plt.plot(t, y_num, 'ro--', markersize=3, label=f'Euler (h={h})')

    plt.title(titulo)
    plt.xlabel("t")
    plt.ylabel("y(t)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(archivo_salida, dpi=150)
    plt.close()

    print(f"Gráfica guardada en: {archivo_salida}")


# ============================================================
# ANÁLISIS DEL TAMAÑO DE PASO
# ============================================================
def analisis_sensibilidad(f, exacta, y0, t0, tn, nombre, archivo):

    pasos = [0.2, 0.1, 0.05, 0.01]

    t_fine = np.linspace(t0, tn, 1000)
    y_fine = exacta(t_fine)

    plt.figure(figsize=(8,5))
    plt.plot(t_fine, y_fine, 'k-', linewidth=2, label='Solución Analítica')

    for h in pasos:
        t, y = metodo_euler(f, y0, t0, tn, h)
        error_max = np.max(np.abs(exacta(t) - y))
        print(f"{nombre} | h={h} | Error máximo = {error_max:.6f}")
        plt.plot(t, y, '--', marker='o', markersize=3, label=f'h={h}')

    plt.title(f"Análisis de Sensibilidad - {nombre}")
    plt.xlabel("t")
    plt.ylabel("y(t)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()

    print(f"Gráfica de análisis guardada en: {archivo}")


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================
def main():

    os.makedirs("graficas", exist_ok=True)
    os.makedirs("tablas", exist_ok=True)

    h = 0.05

    problemas = [
        ("A_lineal", f_a, exacta_a, 2, 0, 2),
        ("B_exponencial", f_b, exacta_b, 10, 0, 5),
        ("C_logistica", f_c, exacta_c, 10, 0, 20),
        ("D_trigonometrica", f_d, exacta_d, 0, 0, 10),
        ("E_bernoulli", f_e, exacta_e, 1, 1, 1.95),
    ]

    for nombre, f, exacta, y0, t0, tn in problemas:

        print(f"\nResolviendo problema {nombre} con h={h}")

        t, y = metodo_euler(f, y0, t0, tn, h)

        generar_tabla(t, y, exacta, f"tablas/{nombre}.csv")

        graficar(t, y, exacta,
                 f"Problema {nombre}",
                 f"graficas/{nombre}.png",
                 h)

    print("\n--- ANÁLISIS DE SENSIBILIDAD ---")

    analisis_sensibilidad(f_c, exacta_c, 10, 0, 20,
                          "Problema C - Logística",
                          "graficas/C_analisis_h.png")

    analisis_sensibilidad(f_e, exacta_e, 1, 1, 1.95,
                          "Problema E - Bernoulli",
                          "graficas/E_analisis_h.png")

    print("\nProceso terminado correctamente.")


if __name__ == "__main__":
    main()