import tkinter as tk
from tkinter import ttk
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

x = sp.symbols('x')
inputs = {}
table_data = []

# =========================
# FUNCTION
# =========================
def get_function():
    expr = sp.sympify(entry_func.get())
    return sp.lambdify(x, expr, "numpy"), expr


# =========================
# METHODS
# =========================
def bisection(f, a, b, tol):
    global table_data
    table_data = []

    for i in range(50):
        c = (a + b)/2
        table_data.append((i+1, c, f(c)))

        if abs(f(c)) < tol:
            return c, i+1

        if f(a)*f(c) < 0:
            b = c
        else:
            a = c

    return c, 50


def regula_falsi(f, a, b, tol):
    global table_data
    table_data = []

    for i in range(50):
        c = (a*f(b) - b*f(a))/(f(b)-f(a))
        table_data.append((i+1, c, f(c)))

        if abs(f(c)) < tol:
            return c, i+1

        if f(a)*f(c) < 0:
            b = c
        else:
            a = c

    return c, 50


def newton(expr, f, x0, tol):
    global table_data
    table_data = []

    df = sp.diff(expr, x)
    df_func = sp.lambdify(x, df, "numpy")

    for i in range(50):
        x1 = x0 - f(x0)/df_func(x0)
        table_data.append((i+1, x1, f(x1)))

        if abs(f(x1)) < tol:
            return x1, i+1

        x0 = x1

    return x1, 50


def secant(f, x0, x1, tol):
    global table_data
    table_data = []

    for i in range(50):
        x2 = x1 - f(x1)*(x1-x0)/(f(x1)-f(x0))
        table_data.append((i+1, x2, f(x2)))

        if abs(f(x2)) < tol:
            return x2, i+1

        x0, x1 = x1, x2

    return x2, 50


# =========================
# FORMULA DISPLAY
# =========================
def show_formula(event=None):

    formulas = {
        "Bisection": "c = (a + b)/2",
        "Regula Falsi": "c = (a f(b) - b f(a)) / (f(b) - f(a))",
        "Newton Raphson": "xₙ₊₁ = xₙ - f(xₙ)/f'(xₙ)",
        "Secant": "xₙ₊₁ = xₙ - f(xₙ)(xₙ-xₙ₋₁)/(f(xₙ)-f(xₙ₋₁))"
    }

    formula_label.config(text=formulas.get(combo.get(), ""))


# =========================
# INPUT FIELDS
# =========================
def create_input(name):

    frame = tk.Frame(input_frame)
    frame.pack(fill="x", pady=2)

    tk.Label(frame, text=name+":", width=10, anchor="w").pack(side="left")

    entry = tk.Entry(frame)
    entry.pack(side="right", fill="x", expand=True)

    inputs[name] = entry


def update_fields(event=None):

    for w in input_frame.winfo_children():
        w.destroy()

    inputs.clear()

    method = combo.get()

    if method in ["Bisection", "Regula Falsi"]:
        create_input("a")
        create_input("b")

    elif method == "Newton Raphson":
        create_input("x0")

    elif method == "Secant":
        create_input("x0")
        create_input("x1")

    show_formula()


# =========================
# ITERATION TABLE
# =========================
def show_table():

    table_win = tk.Toplevel(window)
    table_win.title("Iteration Table")

    text = tk.Text(table_win, width=70, height=20)
    text.pack()

    n = int(entry_tol.get())

    text.insert(tk.END, "Iter     Value        f(Value)\n")
    text.insert(tk.END, "-"*45 + "\n")

    for row in table_data:

        text.insert(
            tk.END,
            f"{row[0]:<8}{row[1]:<{12}.{n}f}{row[2]:<{12}.{n}f}\n"
        )


# =========================
# GRAPH
# =========================
def plot_graph(f, expr, method, inputs):

    xs = np.linspace(-5, 5, 400)
    ys = f(xs)

    plt.figure()

    plt.plot(xs, ys, label="f(x)")
    plt.axhline(0)

    try:

        if method == "Bisection":

            a = float(inputs["a"].get())
            b = float(inputs["b"].get())

            c = (a+b)/2

            plt.axvline(a, linestyle="--")
            plt.axvline(b, linestyle="--")
            plt.axvline(c, color="red", label="Midpoint")

        elif method == "Regula Falsi":

            a = float(inputs["a"].get())
            b = float(inputs["b"].get())

            plt.plot([a,b],[f(a),f(b)],"r-",label="Line AB")

        elif method == "Newton Raphson":

            x0 = float(inputs["x0"].get())

            df = sp.diff(expr,x)
            df_func = sp.lambdify(x,df,"numpy")

            tangent = f(x0)+df_func(x0)*(xs-x0)

            plt.plot(xs,tangent,"r--",label="Tangent")

            plt.scatter(x0,f(x0),color="black")

        elif method == "Secant":

            x0=float(inputs["x0"].get())
            x1=float(inputs["x1"].get())

            plt.plot([x0,x1],[f(x0),f(x1)],"r-",label="Secant Line")

    except:
        pass

    plt.legend()
    plt.title(f"{method} Method Visualization")
    plt.grid()

    plt.show(block=False)


# =========================
# METHOD SUGGESTION
# =========================
def suggest(expr):

    df = sp.diff(expr,x)

    if df != 0:

        return(
            "Best Method: Newton-Raphson (Order = 2)",
            "Alternative: Secant (Order ≈ 1.618)"
        )

    else:

        return(
            "Best Method: Bisection (Order = 1)",
            "Alternative: Regula Falsi"
        )


# =========================
# CALCULATE
# =========================
def calculate():

    try:

        f,expr = get_function()

        method = combo.get()

        n = int(entry_tol.get())

        tol = 10**(-n)

        if method == "Bisection":

            root,it = bisection(
                f,
                float(inputs["a"].get()),
                float(inputs["b"].get()),
                tol
            )

        elif method == "Regula Falsi":

            root,it = regula_falsi(
                f,
                float(inputs["a"].get()),
                float(inputs["b"].get()),
                tol
            )

        elif method == "Newton Raphson":

            root,it = newton(
                expr,
                f,
                float(inputs["x0"].get()),
                tol
            )

        elif method == "Secant":

            root,it = secant(
                f,
                float(inputs["x0"].get()),
                float(inputs["x1"].get()),
                tol
            )

        result_label.config(
            text=f"Root: {root:.{n}f}    Iterations: {it}\nTolerance: 10^-{n}"
        )

        best,alt = suggest(expr)

        suggestion_label.config(text=f"{best}\n{alt}")

        plot_graph(f,expr,method,inputs)

    except Exception as e:

        result_label.config(text=f"Error: {e}")


# =========================
# GUI
# =========================
window = tk.Tk()
window.tk.call('tk', 'scaling', 1.0)  # Fix for macOS HiDPI scaling

window.title("Root Finding Calculator")

window.geometry("600x650")


main_frame = tk.Frame(window)

main_frame.pack(pady=20)


tk.Label(
    main_frame,
    text="Root Finding Calculator",
    font=("Arial",18,"bold")
).pack(pady=10)


tk.Label(main_frame,text="Enter Function f(x):").pack()

entry_func = tk.Entry(main_frame,width=40)

entry_func.pack(pady=5)


tk.Label(main_frame,text="Select Method:").pack()

combo = ttk.Combobox(
    main_frame,
    values=[
        "Bisection",
        "Regula Falsi",
        "Newton Raphson",
        "Secant"
    ],
    width=30
)

combo.pack()

combo.bind("<<ComboboxSelected>>",update_fields)


formula_label = tk.Label(main_frame,fg="blue")

formula_label.pack(pady=5)


input_frame = tk.Frame(main_frame)

input_frame.pack(fill="x",padx=20)


tk.Label(main_frame,text="Tolerance (10^-n):").pack()

entry_tol = tk.Entry(main_frame)

entry_tol.pack()


tk.Button(
    main_frame,
    text="Calculate",
    command=calculate
).pack(pady=10)


result_label = tk.Label(
    main_frame,
    font=("Arial",12)
)

result_label.pack(pady=10)


tk.Button(
    main_frame,
    text="Show Iteration Table",
    command=show_table
).pack(pady=5)


suggestion_label = tk.Label(
    main_frame,
    fg="green",
    font=("Arial",11)
)

suggestion_label.pack(pady=15)


window.mainloop()