import streamlit as st
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

x = sp.symbols('x')

st.title("Root Finding Calculator")

func_str = st.text_input("Enter function f(x)", "x**3 - x - 2")

method = st.selectbox(
    "Select Method",
    ["Bisection","Regula Falsi","Newton Raphson","Secant"]
)

n = st.number_input("Decimal places (n for tolerance = 10^-n)",1,10,4)

tol = 10**(-n)

expr = sp.sympify(func_str)
f = sp.lambdify(x, expr, "numpy")

# --------------------------
# Numerical Methods
# --------------------------

def bisection(a,b):
    for i in range(50):
        c=(a+b)/2
        if abs(f(c))<tol:
            return c,i+1
        if f(a)*f(c)<0:
            b=c
        else:
            a=c
    return c,50

def regula(a,b):
    for i in range(50):
        c=(a*f(b)-b*f(a))/(f(b)-f(a))
        if abs(f(c))<tol:
            return c,i+1
        if f(a)*f(c)<0:
            b=c
        else:
            a=c
    return c,50

def newton(x0):
    df=sp.diff(expr,x)
    df_func=sp.lambdify(x,df,"numpy")
    for i in range(50):
        x1=x0-f(x0)/df_func(x0)
        if abs(f(x1))<tol:
            return x1,i+1
        x0=x1
    return x1,50

def secant(x0,x1):
    for i in range(50):
        x2=x1-f(x1)*(x1-x0)/(f(x1)-f(x0))
        if abs(f(x2))<tol:
            return x2,i+1
        x0,x1=x1,x2
    return x2,50

# --------------------------
# Inputs
# --------------------------

if method in ["Bisection","Regula Falsi"]:
    a=st.number_input("a",value=1.0)
    b=st.number_input("b",value=2.0)

elif method=="Newton Raphson":
    x0=st.number_input("Initial guess x0",value=1.0)

elif method=="Secant":
    x0=st.number_input("x0",value=1.0)
    x1=st.number_input("x1",value=2.0)

# --------------------------
# Calculate
# --------------------------

if st.button("Calculate"):

    if method=="Bisection":
        root,it=bisection(a,b)

    elif method=="Regula Falsi":
        root,it=regula(a,b)

    elif method=="Newton Raphson":
        root,it=newton(x0)

    elif method=="Secant":
        root,it=secant(x0,x1)

    st.success(f"Root ≈ {root:.{n}f}  (Iterations: {it})")

    xs=np.linspace(-5,5,400)
    ys=f(xs)

    fig,ax=plt.subplots()
    ax.plot(xs,ys,label="f(x)")
    ax.axhline(0)
    ax.grid()

    st.pyplot(fig)