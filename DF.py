import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import sympy as sp
from sympy import lambdify
from scipy.linalg import solve_banded
import warnings
warnings.filterwarnings('ignore')

# Set page config for beautiful layout
st.set_page_config(
    page_title="Differential Equation Solver",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beauty
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    .stMetric {
        background-color: #e8f4fd;
        border-radius: 10px;
        padding: 1rem;
    }
    .plotly-graph-div {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .tab-header {
        font-size: 1.5rem;
        color: #2ca02c;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🔢 Advanced Differential Equation Solver</h1>', unsafe_allow_html=True)
st.markdown("Solve ODEs and PDEs interactively with numerical or analytical methods. Enhanced PDE solvers with better numerical schemes!")

# Tabs for ODE vs PDE
tab1, tab2 = st.tabs(["🧮 ODEs (Ordinary)", "🌊 PDEs (Partial)"])

with tab1:
    # [ODE code remains the same as previous]
    # Sidebar for equation selection
    st.sidebar.header("📊 Equation Selection")
    equation_type = st.sidebar.selectbox(
        "Choose Equation Type",
        ["First-Order (dy/dt = f(t,y))", "Second-Order (d²y/dt² = f(t,y,dy/dt))", "Lorenz System (3D Chaos)"]
    )

    # Method selection
    method_type = st.sidebar.radio("Solution Method", ["Numerical", "Analytical"])

    # Time and initial conditions
    st.sidebar.header("⏱️ Time Parameters")
    t_span = st.sidebar.slider("Time Span [t_start, t_end]", value=(0.0, 10.0), step=0.1, key="t_span_ode")
    if method_type == "Numerical":
        t_eval = np.linspace(t_span[0], t_span[1], 1000)
    else:
        t_eval = np.linspace(t_span[0], t_span[1], 100)

    st.sidebar.header("🏁 Initial Conditions")
    if equation_type == "First-Order (dy/dt = f(t,y))":
        y0 = st.sidebar.number_input("y(0)", value=1.0, key="y0_first")
        if method_type == "Analytical":
            t_sym = sp.symbols('t')
            y_sym = sp.Function('y')(t_sym)
    elif equation_type == "Second-Order (d²y/dt² = f(t,y,dy/dt))":
        y0 = st.sidebar.number_input("y(0)", value=1.0, key="y0_second")
        v0 = st.sidebar.number_input("dy/dt(0)", value=0.0, key="v0")
        if method_type == "Analytical":
            t_sym = sp.symbols('t')
            y_sym = sp.Function('y')(t_sym)
    elif equation_type == "Lorenz System (3D Chaos)":
        x0 = st.sidebar.number_input("x(0)", value=0.1, key="x0")
        y0 = st.sidebar.number_input("y(0)", value=0.0, key="y0_lorenz")
        z0 = st.sidebar.number_input("z(0)", value=0.0, key="z0")
        sigma = st.sidebar.number_input("σ (Sigma)", value=10.0, key="sigma")
        rho = st.sidebar.number_input("ρ (Rho)", value=28.0, key="rho")
        beta = st.sidebar.number_input("β (Beta)", value=8/3, key="beta")
        # Analytical not supported for Lorenz
        method_type = "Numerical"
        st.sidebar.warning("Analytical method not available for Lorenz system.")

    # Preset equations for numerical
    if method_type == "Numerical":
        if equation_type == "First-Order (dy/dt = f(t,y))":
            preset = st.sidebar.selectbox("Preset Equation", ["Custom", "Exponential Growth: y' = y", "Logistic: y' = y(1-y)", "Decay: y' = -y"])
            if preset == "Custom":
                f_str = st.sidebar.text_input("Define f(t,y) as Python expression (e.g., y * np.sin(t))", value="y", key="f_custom")
                try:
                    f = lambda t, y: eval(f_str, {"np": np, "t": t, "y": y})
                except:
                    st.sidebar.error("Invalid expression!")
                    f = lambda t, y: y  # Default
            elif preset == "Exponential Growth: y' = y":
                f = lambda t, y: y
            elif preset == "Logistic: y' = y(1-y)":
                f = lambda t, y: y * (1 - y)
            elif preset == "Decay: y' = -y":
                f = lambda t, y: -y

        elif equation_type == "Second-Order (d²y/dt² = f(t,y,dy/dt))":
            preset = st.sidebar.selectbox("Preset Equation", ["Custom", "Simple Harmonic: y'' = -y", "Damped: y'' = -y - 0.1 y'", "Van der Pol: y'' = μ(1-y²)y' - y"])
            mu = st.sidebar.number_input("μ for Van der Pol", value=2.0, key="mu_vdp") if "Van der Pol" in preset else 0
            if preset == "Custom":
                f_str = st.sidebar.text_input("Define f(t,y,v) as Python expression (e.g., -y - 0.1*v)", value="-y", key="f_custom_sec")
                try:
                    f_sec = lambda t, y, v: eval(f_str, {"np": np, "t": t, "y": y, "v": v})
                except:
                    st.sidebar.error("Invalid expression!")
                    f_sec = lambda t, y, v: -y
            elif preset == "Simple Harmonic: y'' = -y":
                f_sec = lambda t, y, v: -y
            elif preset == "Damped: y'' = -y - 0.1 y'":
                f_sec = lambda t, y, v: -y - 0.1 * v
            elif preset == "Van der Pol: y'' = μ(1-y²)y' - y":
                f_sec = lambda t, y, v: mu * (1 - y**2) * v - y

    # Analytical inputs
    elif method_type == "Analytical":
        if equation_type == "First-Order (dy/dt = f(t,y))":
            ode_str = st.sidebar.text_input("Enter ODE (SymPy format): dy/dt = ", value="y", key="ode_analytical_first")
            try:
                ode_eq = sp.Eq(y_sym.diff(t_sym), sp.sympify(ode_str, locals={'y': y_sym}))
                sol_analytical = sp.dsolve(ode_eq, y_sym)
                st.sidebar.success("Solution found!")
            except Exception as e:
                st.sidebar.error(f"Error solving: {e}")
                sol_analytical = None
        elif equation_type == "Second-Order (d²y/dt² = f(t,y,dy/dt))":
            ypp = y_sym.diff(t_sym, 2)
            yp = y_sym.diff(t_sym)
            ode_str = st.sidebar.text_input("Enter ODE (SymPy format): d²y/dt² = ", value="-y", key="ode_analytical_sec")
            try:
                ode_eq = sp.Eq(ypp, sp.sympify(ode_str, locals={'y': y_sym, 'yp': yp}))
                sol_analytical = sp.dsolve(ode_eq, y_sym)
                st.sidebar.success("Solution found!")
            except Exception as e:
                st.sidebar.error(f"Error solving: {e}")
                sol_analytical = None

    # Solve button
    if st.button("🚀 Solve & Visualize", type="primary"):
        with st.spinner("Solving..."):
            if method_type == "Numerical":
                if equation_type == "First-Order (dy/dt = f(t,y))":
                    sol = solve_ivp(f, t_span, [y0], t_eval=t_eval, method='RK45')
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=sol.t, y=sol.y[0], mode='lines', name='y(t)', line=dict(color='#1f77b4', width=3)))
                    fig.update_layout(title=f"Numerical Solution: Time Series y(t)", xaxis_title="t", yaxis_title="y(t)", template='plotly_white', height=500)
                    st.plotly_chart(fig, use_container_width=True)

                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Initial Value", y0)
                    with col2:
                        st.metric("Final Value", f"{sol.y[0][-1]:.2f}")
                    with col3:
                        st.metric("Max Value", f"{np.max(sol.y[0]):.2f}")

                elif equation_type == "Second-Order (d²y/dt² = f(t,y,dy/dt))":
                    def sys(t, Y):
                        y, v = Y
                        return [v, f_sec(t, y, v)]
                    y0_full = [y0, v0]
                    sol = solve_ivp(sys, t_span, y0_full, t_eval=t_eval, method='RK45')
                    fig = make_subplots(rows=2, cols=1, subplot_titles=('Time Series y(t)', 'Time Series dy/dt (t)'), vertical_spacing=0.1)
                    fig.add_trace(go.Scatter(x=sol.t, y=sol.y[0], mode='lines', name='y(t)', line=dict(color='#ff7f0e')), row=1, col=1)
                    fig.add_trace(go.Scatter(x=sol.t, y=sol.y[1], mode='lines', name='v(t)', line=dict(color='#2ca02c')), row=2, col=1)
                    fig.update_layout(title=f"Numerical Solution: Time Series", template='plotly_white', height=600)
                    st.plotly_chart(fig, use_container_width=True)

                    # Phase portrait
                    fig_phase = px.scatter(x=sol.y[1], y=sol.y[0], title="Phase Portrait (v vs y)", labels={'x':'dy/dt', 'y':'y'}, template='plotly_white')
                    fig_phase.add_trace(go.Scatter(x=[sol.y[1][0]], y=[sol.y[0][0]], mode='markers', marker=dict(color='red', size=10), name='Initial'))
                    st.plotly_chart(fig_phase, use_container_width=True)

                elif equation_type == "Lorenz System (3D Chaos)":
                    def lorenz(t, X):
                        x, y, z = X
                        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]
                    X0 = [x0, y0, z0]
                    sol = solve_ivp(lorenz, t_span, X0, t_eval=t_eval, method='RK45', rtol=1e-6)
                    fig_ts = make_subplots(rows=3, cols=1, subplot_titles=('Time Series x(t)', 'Time Series y(t)', 'Time Series z(t)'), vertical_spacing=0.1)
                    fig_ts.add_trace(go.Scatter(x=sol.t, y=sol.y[0], mode='lines', name='x(t)', line=dict(color='#d62728')), row=1, col=1)
                    fig_ts.add_trace(go.Scatter(x=sol.t, y=sol.y[1], mode='lines', name='y(t)', line=dict(color='#9467bd')), row=2, col=1)
                    fig_ts.add_trace(go.Scatter(x=sol.t, y=sol.y[2], mode='lines', name='z(t)', line=dict(color='#8c564b')), row=3, col=1)
                    fig_ts.update_layout(title="Time Series for Lorenz System", template='plotly_white', height=700)
                    st.plotly_chart(fig_ts, use_container_width=True)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter3d(x=sol.y[0], y=sol.y[1], z=sol.y[2], mode='lines', name='Trajectory', line=dict(color='#d62728', width=4)))
                    fig.update_layout(title="Lorenz Attractor", scene=dict(xaxis_title='x', yaxis_title='y', zaxis_title='z'), template='plotly_white', height=600)
                    st.plotly_chart(fig, use_container_width=True)

                    # Projections
                    col1, col2 = st.columns(2)
                    with col1:
                        fig_proj1 = px.scatter(x=sol.y[0], y=sol.y[1], title="x vs y Projection")
                        st.plotly_chart(fig_proj1, use_container_width=True)
                    with col2:
                        fig_proj2 = px.scatter(x=sol.y[0], y=sol.y[2], title="x vs z Projection")
                        st.plotly_chart(fig_proj2, use_container_width=True)

            elif method_type == "Analytical" and sol_analytical is not None:
                st.latex(sp.latex(sol_analytical))
                try:
                    func = lambdify(t_sym, sol_analytical.rhs, 'numpy')
                    y_vals = func(t_eval)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=t_eval, y=y_vals, mode='lines', name='y(t)', line=dict(color='#9467bd', width=3, dash='dash')))
                    fig.update_layout(title="Analytical Solution: Time Series y(t)", xaxis_title="t", yaxis_title="y(t)", template='plotly_white', height=500)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.warning(f"Could not plot analytical solution: {e}")

with tab2:
    st.markdown('<h2 class="tab-header">Partial Differential Equations</h2>', unsafe_allow_html=True)
    st.info("Enhanced numerical solutions using method of lines and improved schemes for stability and accuracy.")
    
    pde_method = st.selectbox("PDE Type", 
                              ["1D Heat Equation: ∂u/∂t = α ∂²u/∂x²", 
                               "1D Advection-Dispersion: ∂C/∂t = D ∂²C/∂x² - v ∂C/∂x",
                               "1D Shallow Water: ∂h/∂t + ∂(hu)/∂x = 0, ∂(hu)/∂t + ∂(hu² + gh²/2)/∂x = 0",
                               "1D Richards: ∂θ/∂t = ∂/∂z [K(θ) (∂h/∂z + 1)] (Simplified)"])
    
    # Common Parameters
    st.sidebar.header("📐 Spatial Parameters")
    L = st.sidebar.number_input("Domain Length L", value=1.0, key="L_pde")
    Nx = st.sidebar.slider("Number of Spatial Points", min_value=50, max_value=200, value=100, key="Nx_pde")
    x = np.linspace(0, L, Nx)
    dx = x[1] - x[0]
    
    st.sidebar.header("⏱️ Time Parameters")
    t_max = st.sidebar.number_input("Max Time", value=0.5, key="t_max_pde")
    Nt = st.sidebar.slider("Number of Time Steps", min_value=100, max_value=1000, value=500, key="Nt_pde")
    t_pde = np.linspace(0, t_max, Nt)
    dt = t_max / Nt
    
    # Time series fixed point
    st.sidebar.header("📈 Time Series at Fixed Point")
    x_fixed = st.sidebar.slider("Select x for time series", value=L/2, min_value=0.0, max_value=L, step=dx)
    idx_fixed = np.argmin(np.abs(x - x_fixed))
    
    # PDE-specific parameters
    if pde_method == "1D Heat Equation: ∂u/∂t = α ∂²u/∂x²":
        st.sidebar.header("🔥 Physical Parameters")
        alpha = st.sidebar.number_input("Thermal Diffusivity α", value=0.01, key="alpha")
        scheme = st.sidebar.selectbox("Scheme", ["Explicit", "Crank-Nicolson"])
        
        st.sidebar.header("🏁 Conditions")
        u_init_str = st.sidebar.text_input("Initial Condition u(x,0) as Python expression (e.g., np.sin(np.pi * x))", value="np.sin(np.pi * x / L)", key="u_init_heat")
        try:
            u0 = eval(u_init_str, {"np": np, "x": x, "L": L})
        except:
            st.sidebar.error("Invalid initial condition!")
            u0 = np.sin(np.pi * x / L)
        
        bc_type = st.sidebar.selectbox("Boundary Conditions", ["Dirichlet (u(0,t)=0, u(L,t)=0)", "Neumann (du/dx(0,t)=0, du/dx(L,t)=0)"])
        
        pde_analytical = st.sidebar.checkbox("Show Analytical Solution (for simple IC/BC)")
    
    elif pde_method == "1D Advection-Dispersion: ∂C/∂t = D ∂²C/∂x² - v ∂C/∂x":
        st.sidebar.header("🌊 Physical Parameters")
        D = st.sidebar.number_input("Dispersion Coefficient D", value=0.01, key="D")
        v = st.sidebar.number_input("Advection Velocity v", value=0.1, key="v")
        
        st.sidebar.header("🏁 Conditions")
        C_init_str = st.sidebar.text_input("Initial Condition C(x,0) as Python expression (e.g., np.exp(-(x-0.2)**2 / 0.01))", value="np.exp(-(x-0.2)**2 / 0.01)", key="C_init")
        try:
            C0 = eval(C_init_str, {"np": np, "x": x, "L": L})
        except:
            st.sidebar.error("Invalid initial condition!")
            C0 = np.exp(-(x-0.2)**2 / 0.01)
        
        bc_type = st.sidebar.selectbox("Boundary Conditions", ["Dirichlet (C(0,t)=0, C(L,t)=0)", "Periodic"])
    
    elif pde_method == "1D Shallow Water: ∂h/∂t + ∂(hu)/∂x = 0, ∂(hu)/∂t + ∂(hu² + gh²/2)/∂x = 0":
        st.sidebar.header("🌊 Physical Parameters")
        g = st.sidebar.number_input("Gravity g", value=9.81, key="g")
        
        st.sidebar.header("🏁 Conditions")
        h_left = st.sidebar.number_input("Left Water Height h_left", value=1.0, key="h_left")
        h_right = st.sidebar.number_input("Right Water Height h_right", value=0.1, key="h_right")
        u0 = np.zeros(Nx)  # Initial velocity zero
        h0 = np.ones(Nx) * h_right
        h0[:Nx//2] = h_left  # Dam break initial condition
        Q0 = np.vstack((h0, h0 * u0))
    
    elif pde_method == "1D Richards: ∂θ/∂t = ∂/∂z [K(θ) (∂h/∂z + 1)] (Simplified)":
        st.sidebar.header("🌱 Soil Parameters (van Genuchten simplified)")
        alpha_vg = st.sidebar.number_input("α (1/m)", value=0.036, key="alpha_vg")
        n_vg = st.sidebar.number_input("n", value=1.56, key="n_vg")
        theta_r = st.sidebar.number_input("Residual θ_r", value=0.067, key="theta_r")
        theta_s = st.sidebar.number_input("Saturated θ_s", value=0.299, key="theta_s")
        K_s = st.sidebar.number_input("Saturated K (m/s)", value=2.0e-6, key="Ks")
        
        st.sidebar.header("🏁 Conditions")
        h_init = st.sidebar.number_input("Initial Pressure Head h (m)", value=-1.0, key="h_init")
        h_top = st.sidebar.number_input("Top BC h_top (m)", value=0.0, key="h_top")
        h_bottom = st.sidebar.number_input("Bottom BC h_bottom (m)", value=-100.0, key="h_bottom")
        h0 = np.full(Nx, h_init)
        theta0 = theta_func(h0, theta_r, theta_s, alpha_vg, n_vg)  # define later
    
    # Define helper functions for Richards
    def Se(h, alpha_vg, n_vg):
        m = 1 - 1/n_vg
        return np.where(h >= 0, 1.0, 1 / (1 + (alpha_vg * np.abs(h))**n_vg)**m )

    def theta_func(h, theta_r, theta_s, alpha_vg, n_vg):
        return theta_r + (theta_s - theta_r) * Se(h, alpha_vg, n_vg)

    def K_func(h, K_s, alpha_vg, n_vg):
        Se_val = Se(h, alpha_vg, n_vg)
        m = 1 - 1/n_vg
        Kr = (1 - (1 - Se_val**(1/m))**m)**2
        return K_s * Se_val**0.5 * Kr

    def h_from_theta(theta_val, theta_r, theta_s, alpha_vg, n_vg):
        Se = np.clip((theta_val - theta_r) / (theta_s - theta_r), 1e-10, 1)
        m = 1 - 1/n_vg
        h = -1 / alpha_vg * ((1/Se)**(1/m) - 1)**(1/n_vg)
        return h

    # Solve button for PDE
    if st.button("🔥 Solve PDE", type="primary"):
        with st.spinner("Solving PDE..."):
            if pde_method == "1D Heat Equation: ∂u/∂t = α ∂²u/∂x²":
                if scheme == "Explicit":
                    def rhs_heat(t, u):
                        dudt = np.zeros_like(u)
                        dudt[1:-1] = alpha * (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
                        if bc_type == "Dirichlet":
                            dudt[0] = 0
                            dudt[-1] = 0
                        else:  # Neumann
                            dudt[0] = alpha * (u[1] - u[0]) / dx**2 * 2
                            dudt[-1] = alpha * (u[-1] - u[-2]) / dx**2 * 2
                        return dudt
                    sol = solve_ivp(rhs_heat, [0, t_max], u0, t_eval=t_pde, method='RK45')
                    u = sol.y.T
                else:  # Crank-Nicolson
                    r = alpha * dt / dx**2
                    # Tridiagonal for A and B
                    # A: -r, 1+2r, -r
                    # B: r, 1-2r, r
                    lower = np.array([-r] * (Nx-1))
                    diag_a = np.array([1 + 2*r] * Nx)
                    upper = np.array([-r] * (Nx-1))
                    lower_b = np.array([r] * (Nx-1))
                    diag_b = np.array([1 - 2*r] * Nx)
                    upper_b = np.array([r] * (Nx-1))
                    # For boundary, adjust for Dirichlet 0
                    if bc_type == "Dirichlet":
                        diag_a[0] = 1
                        diag_a[-1] = 1
                        diag_b[0] = 1
                        diag_b[-1] = 1
                        lower[0] = 0
                        upper[-1] = 0
                        lower_b[0] = 0
                        upper_b[-1] = 0
                    u = np.zeros((Nt, Nx))
                    u[0] = u0
                    for n in range(1, Nt):
                        # Banded solve
                        ab_a = np.vstack((lower, diag_a, upper)).T
                        ab_b = np.vstack((lower_b, diag_b, upper_b)).T
                        bu = solve_banded((1,1), ab_b, u[n-1])
                        u[n] = solve_banded((1,1), ab_a, bu)
                
                # Plots
                fig_snap = go.Figure()
                indices = [0, Nt//4, Nt//2, 3*Nt//4, Nt-1]
                for i in indices:
                    fig_snap.add_trace(go.Scatter(x=x, y=u[i], mode='lines', name=f't={t_pde[i]:.3f}', line=dict(width=2)))
                fig_snap.update_layout(title="Spatial Snapshots: u(x,t)", xaxis_title="x", yaxis_title="u(x,t)", template='plotly_white', height=500)
                st.plotly_chart(fig_snap, use_container_width=True)
                
                fig_heat = go.Figure(data=go.Heatmap(z=u, x=x, y=t_pde, colorscale='Viridis'))
                fig_heat.update_layout(title="Heatmap: u(x,t)", xaxis_title="x", yaxis_title="t", template='plotly_white', height=500)
                st.plotly_chart(fig_heat, use_container_width=True)
                
                u_ts = u[:, idx_fixed]
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=t_pde, y=u_ts, mode='lines', name=f'u(x={x[idx_fixed]:.2f}, t)', line=dict(color='#1f77b4', width=3)))
                fig_ts.update_layout(title=f"Time Series: u at x={x[idx_fixed]:.2f}", xaxis_title="t", yaxis_title="u", template='plotly_white', height=500)
                st.plotly_chart(fig_ts, use_container_width=True)
                
                if pde_analytical:
                    # Simple analytical for sin initial, Dirichlet
                    if "np.sin(np.pi * x / L)" in u_init_str:
                        n_max = 5
                        u_anal = np.zeros((len(t_pde), len(x)))
                        for i, ti in enumerate(t_pde):
                            for n in range(1, n_max+1):
                                u_anal[i, :] += (2 / (n * np.pi)) * np.sin(n * np.pi * x / L) * np.exp(-alpha * (n * np.pi / L)**2 * ti)
                        fig_anal = go.Figure()
                        for i in indices:
                            fig_anal.add_trace(go.Scatter(x=x, y=u_anal[i], mode='lines', name=f't={t_pde[i]:.3f} (Anal)', line=dict(width=2, dash='dot')))
                        fig_anal.update_layout(title="Analytical Solution (Fourier Series)", xaxis_title="x", yaxis_title="u(x,t)", template='plotly_white', height=500)
                        st.plotly_chart(fig_anal, use_container_width=True)
                        st.latex(r"u(x,t) = \sum_{n=1}^{\infty} \frac{2}{n\pi} \sin\left(\frac{n\pi x}{L}\right) \exp\left(-\alpha \left(\frac{n\pi}{L}\right)^2 t\right)")

            elif pde_method == "1D Advection-Dispersion: ∂C/∂t = D ∂²C/∂x² - v ∂C/∂x":
                def rhs_ad(t, C):
                    dCdt = np.zeros_like(C)
                    # Dispersion central
                    dCdt[1:-1] += D * (C[2:] - 2*C[1:-1] + C[:-2]) / dx**2
                    # Advection upwind (v > 0, backward difference)
                    dCdt[1:-1] += -v * (C[1:-1] - C[:-2]) / dx
                    if bc_type == "Dirichlet":
                        dCdt[0] = 0
                        dCdt[-1] = 0
                    else:  # Periodic
                        dCdt[0] = D * (C[1] - 2*C[0] + C[-1]) / dx**2 - v * (C[0] - C[-1]) / dx
                        dCdt[-1] = D * (C[0] - 2*C[-1] + C[-2]) / dx**2 - v * (C[-1] - C[-2]) / dx
                    return dCdt
                sol = solve_ivp(rhs_ad, [0, t_max], C0, t_eval=t_pde, method='RK45', rtol=1e-6)
                C = sol.y.T
                
                # Plots
                fig_snap = go.Figure()
                for i in indices:
                    fig_snap.add_trace(go.Scatter(x=x, y=C[i], mode='lines', name=f't={t_pde[i]:.3f}', line=dict(width=2)))
                fig_snap.update_layout(title="Spatial Snapshots: C(x,t)", xaxis_title="x", yaxis_title="C(x,t)", template='plotly_white', height=500)
                st.plotly_chart(fig_snap, use_container_width=True)
                
                fig_heat = go.Figure(data=go.Heatmap(z=C, x=x, y=t_pde, colorscale='Plasma'))
                fig_heat.update_layout(title="Heatmap: C(x,t)", xaxis_title="x", yaxis_title="t", template='plotly_white', height=500)
                st.plotly_chart(fig_heat, use_container_width=True)
                
                C_ts = C[:, idx_fixed]
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=t_pde, y=C_ts, mode='lines', name=f'C(x={x[idx_fixed]:.2f}, t)', line=dict(color='#1f77b4', width=3)))
                fig_ts.update_layout(title=f"Time Series: C at x={x[idx_fixed]:.2f}", xaxis_title="t", yaxis_title="C", template='plotly_white', height=500)
                st.plotly_chart(fig_ts, use_container_width=True)

            elif pde_method == "1D Shallow Water: ∂h/∂t + ∂(hu)/∂x = 0, ∂(hu)/∂t + ∂(hu² + gh²/2)/∂x = 0":
                def rhs_sw(t, Q):
                    h = Q[0]
                    q = Q[1]
                    u = q / (h + 1e-10)
                    Fh = q
                    Fq = q**2 / (h + 1e-10) + 0.5 * g * h**2
                    dQdt = np.zeros_like(Q)
                    dQdt[0, 1:-1] = - (Fh[1:-1+1] - Fh[1:-1-1]) / (2*dx)
                    dQdt[1, 1:-1] = - (Fq[1:-1+1] - Fq[1:-1-1]) / (2*dx)
                    # BC: reflective for dam break
                    dQdt[0, 0] = 0
                    dQdt[1, 0] = 0
                    dQdt[0, -1] = 0
                    dQdt[1, -1] = 0
                    return dQdt
                sol = solve_ivp(rhs_sw, [0, t_max], Q0.flatten(), t_eval=t_pde, method='RK45', rtol=1e-5)
                Q = sol.y.reshape((Nt, 2, Nx)).transpose(0,2,1)
                h = Q[:,:,0]
                u = Q[:,:,1] / (h + 1e-10)
                
                # Plots
                fig_h = go.Figure()
                for i in indices:
                    fig_h.add_trace(go.Scatter(x=x, y=h[i], mode='lines', name=f'h t={t_pde[i]:.3f}'))
                fig_h.update_layout(title="Spatial Snapshots: Water Height h(x,t)", xaxis_title="x", yaxis_title="h", template='plotly_white')
                st.plotly_chart(fig_h, use_container_width=True)
                
                fig_u = go.Figure()
                for i in indices:
                    fig_u.add_trace(go.Scatter(x=x, y=u[i], mode='lines', name=f'u t={t_pde[i]:.3f}'))
                fig_u.update_layout(title="Spatial Snapshots: Velocity u(x,t)", xaxis_title="x", yaxis_title="u", template='plotly_white')
                st.plotly_chart(fig_u, use_container_width=True)
                
                h_ts = h[:, idx_fixed]
                u_ts = u[:, idx_fixed]
                fig_ts = make_subplots(rows=2, cols=1, subplot_titles=(f'Time Series h at x={x[idx_fixed]:.2f}', f'Time Series u at x={x[idx_fixed]:.2f}'), vertical_spacing=0.1)
                fig_ts.add_trace(go.Scatter(x=t_pde, y=h_ts, mode='lines', name='h(t)', line=dict(color='#ff7f0e')), row=1, col=1)
                fig_ts.add_trace(go.Scatter(x=t_pde, y=u_ts, mode='lines', name='u(t)', line=dict(color='#2ca02c')), row=2, col=1)
                fig_ts.update_layout(title="Time Series at Fixed Point", template='plotly_white', height=600)
                st.plotly_chart(fig_ts, use_container_width=True)

            elif pde_method == "1D Richards: ∂θ/∂t = ∂/∂z [K(θ) (∂h/∂z + 1)] (Simplified)":
                theta0 = theta_func(h0, theta_r, theta_s, alpha_vg, n_vg)
                theta_top = theta_func(np.array([h_top]), theta_r, theta_s, alpha_vg, n_vg)[0]
                theta_bottom = theta_func(np.array([h_bottom]), theta_r, theta_s, alpha_vg, n_vg)[0]
                
                def rhs_rich(t, theta):
                    h = h_from_theta(theta, theta_r, theta_s, alpha_vg, n_vg)
                    K = K_func(h, K_s, alpha_vg, n_vg)
                    flux = np.zeros(Nx + 1)
                    # Interior fluxes
                    for i in range(1, Nx):
                        K_int = 0.5 * (K[i-1] + K[i])
                        dh = (h[i] - h[i-1]) / dx
                        flux[i] = K_int * (dh + 1)
                    # Boundary fluxes
                    # Top: head BC, approximate flux using h_top
                    K_top = K[0]
                    dh_top = (h[0] - h_top) / (dx / 2)
                    flux[0] = K_top * (dh_top + 1)
                    # Bottom
                    K_bot = K[-1]
                    dh_bot = (h_bottom - h[-1]) / (dx / 2)
                    flux[-1] = K_bot * (dh_bot + 1)
                    dthetadt = np.zeros_like(theta)
                    dthetadt = (flux[1:] - flux[:-1]) / dx
                    return dthetadt
                
                sol = solve_ivp(rhs_rich, [0, t_max], theta0, t_eval=t_pde, method='BDF', rtol=1e-4)
                theta = sol.y.T
                # Enforce BC
                for n in range(Nt):
                    theta[n, 0] = theta_top
                    theta[n, -1] = theta_bottom
                h = h_from_theta(theta, theta_r, theta_s, alpha_vg, n_vg)
                
                # Plots
                fig_theta = go.Figure()
                for i in indices:
                    fig_theta.add_trace(go.Scatter(x=x, y=theta[i], mode='lines', name=f'θ t={t_pde[i]:.3f}'))
                fig_theta.update_layout(title="Spatial Snapshots: Moisture Content θ(x,t)", xaxis_title="Depth x (m)", yaxis_title="θ", template='plotly_white')
                st.plotly_chart(fig_theta, use_container_width=True)
                
                fig_h = go.Figure()
                for i in indices:
                    fig_h.add_trace(go.Scatter(x=x, y=h[i], mode='lines', name=f'h t={t_pde[i]:.3f}'))
                fig_h.update_layout(title="Spatial Snapshots: Pressure Head h(x,t)", xaxis_title="Depth x (m)", yaxis_title="h (m)", template='plotly_white')
                st.plotly_chart(fig_h, use_container_width=True)
                
                theta_ts = theta[:, idx_fixed]
                h_ts = h[:, idx_fixed]
                fig_ts = make_subplots(rows=2, cols=1, subplot_titles=(f'Time Series θ at x={x[idx_fixed]:.2f}', f'Time Series h at x={x[idx_fixed]:.2f}'), vertical_spacing=0.1)
                fig_ts.add_trace(go.Scatter(x=t_pde, y=theta_ts, mode='lines', name='θ(t)', line=dict(color='#ff7f0e')), row=1, col=1)
                fig_ts.add_trace(go.Scatter(x=t_pde, y=h_ts, mode='lines', name='h(t)', line=dict(color='#2ca02c')), row=2, col=1)
                fig_ts.update_layout(title="Time Series at Fixed Point", template='plotly_white', height=600)
                st.plotly_chart(fig_ts, use_container_width=True)
                st.info("Enhanced Richards solver using method of lines with BDF for stiffness. BC enforced post-step.")

# Footer
st.markdown("---")
st.markdown("**Built with ❤️ using Streamlit, SciPy & SymPy** | Enhanced PDE solvers: Crank-Nicolson for Heat, Upwind for Advection, Central for Shallow Water, Method of Lines for Richards.")