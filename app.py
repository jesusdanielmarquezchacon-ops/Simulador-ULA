import streamlit as st
import numpy as np
from scipy import signal
import plotly.graph_objs as go

# --- Configuración de la Página ---
st.set_page_config(page_title="Simulador de Control - ULA", layout="wide")

st.title("🏭 Dinámica y Control de Procesos - ULA")
st.markdown("""
**Simulador Interactivo:** Ajuste los parámetros y analice la respuesta transitoria.
""")

# --- Estilos CSS personalizados para métricas ---
st.markdown("""
<style>
div[data-testid="stMetricValue"] {
    font-size: 1.2rem;
}
</style>
""", unsafe_allow_html=True)

# --- Layout: 2 Columnas (Sidebar y Principal) ---
col_conf, col_main = st.columns([1, 3])

with col_conf:
    st.header("1. Configuración")
    
    # Selección de Sistema
    tipo_sistema = st.selectbox(
        "Tipo de Sistema",
        [
            "Primer Orden",
            "Segundo Orden",
            "Primer Orden con Tiempo Muerto",
            "Segundo Orden con Tiempo Muerto",
            "Dos Sistemas de 1er Orden en Serie"
        ]
    )

    # Variables Globales
    t_end = st.number_input("Tiempo Simulación (min)", 10.0, 200.0, 50.0, step=5.0)
    dt = 0.05 # Paso de tiempo más fino para mejor cálculo numérico
    t = np.arange(0, t_end + dt, dt)

    # Inicialización de parámetros
    num, den = [1], [1]
    theta = 0.0
    tau, zeta = 1.0, 1.0 # Valores por defecto para cálculos
    
    # Lógica de Parámetros
    if "Primer Orden" in tipo_sistema:
        st.subheader("Parámetros G(s)")
        K = st.slider("Ganancia (K)", 0.1, 10.0, 2.0)
        tau = st.slider("Cte. Tiempo (tau)", 0.1, 20.0, 5.0)
        num = [K]
        den = [tau, 1]
        
        if "Serie" in tipo_sistema:
            st.markdown("---")
            st.subheader("Segundo Sistema")
            K2 = st.slider("Ganancia 2 (K2)", 0.1, 10.0, 1.5)
            tau2 = st.slider("Cte. Tiempo 2 (tau2)", 0.1, 20.0, 3.0)
            
            s1 = signal.TransferFunction([K], [tau, 1])
            s2 = signal.TransferFunction([K2], [tau2, 1])
            num = np.convolve(s1.num, s2.num)
            den = np.convolve(s1.den, s2.den)
            
    elif "Segundo Orden" in tipo_sistema:
        st.subheader("Parámetros G(s)")
        K = st.slider("Ganancia (K)", 0.1, 10.0, 2.0)
        tau = st.slider("Cte. Tiempo (tau)", 0.1, 10.0, 2.0)
        zeta = st.slider("Amortiguamiento (zeta)", 0.0, 2.0, 0.4)
        num = [K]
        den = [tau**2, 2*zeta*tau, 1]

    if "Tiempo Muerto" in tipo_sistema:
        st.markdown("---")
        theta = st.slider("Tiempo Muerto (theta)", 0.0, 20.0, 5.0)

    # Configuración de Entrada
    st.markdown("---")
    st.header("2. Entrada u(t)")
    tipo_entrada = st.selectbox("Señal", ["Escalón", "Impulso", "Seno", "Rampa"])
    
    u = np.zeros_like(t)
    mag_entrada = 1.0 # Valor por defecto para cálculos
    
    if tipo_entrada == "Escalón":
        mag_entrada = st.number_input("Magnitud Escalón", value=1.0)
        t_step = st.number_input("Tiempo del salto", value=1.0)
        u[t >= t_step] = mag_entrada
        
    elif tipo_entrada == "Impulso":
        mag_entrada = st.number_input("Área del Impulso", value=1.0)
        idx = 10
        u[idx] = mag_entrada / dt
        
    elif tipo_entrada == "Seno":
        amp = st.number_input("Amplitud", value=1.0)
        w = st.number_input("Frecuencia (rad/min)", value=1.0)
        u = amp * np.sin(w * t)
        
    elif tipo_entrada == "Rampa":
        pend = st.number_input("Pendiente", value=0.5)
        u = pend * t

# --- Simulación ---
sys = signal.TransferFunction(num, den)
tout, y, _ = signal.lsim(sys, U=u, T=t)

# Aplicar Tiempo Muerto
if theta > 0:
    steps_delay = int(np.round(theta / dt))
    y = np.pad(y, (steps_delay, 0), 'constant')[:len(y)]

# --- CÁLCULOS DE DESEMPEÑO (Solo para Escalón) ---
settling_time = None
overshoot = None
periodo_osc = None
peak_val = 0
final_val = 0

if tipo_entrada == "Escalón":
    final_val = y[-1]
    peak_val = np.max(y)
    
    # 1. Overshoot (%)
    if final_val != 0:
        if peak_val > final_val:
            overshoot = ((peak_val - final_val) / final_val) * 100
        else:
            overshoot = 0.0

    # 2. Tiempo de Asentamiento (Criterio 2%)
    # Buscamos el último momento donde la señal estuvo fuera del 2% del valor final
    margen = 0.02 * final_val
    lower_bound = final_val - margen
    upper_bound = final_val + margen
    
    # Indices donde está FUERA de los límites
    out_indices = np.where((y < lower_bound) | (y > upper_bound))[0]
    
    if len(out_indices) > 0:
        # El tiempo de asentamiento es el tiempo del último índice fuera + un paso
        last_idx = out_indices[-1]
        if last_idx < len(t) - 1:
            settling_time = t[last_idx]
        else:
            settling_time = t_end # No se asentó en el tiempo simulado
    else:
        settling_time = 0.0

    # 3. Período de Oscilación (Solo 2do Orden Subamortiguado)
    if "Segundo Orden" in tipo_sistema and 0 < zeta < 1:
        # Frecuencia natural wn = 1/tau (en la forma tau^2 s^2...)
        wn = 1.0 / tau
        # Frecuencia amortiguada wd
        wd = wn * np.sqrt(1 - zeta**2)
        if wd > 0:
            periodo_osc = (2 * np.pi) / wd

# --- Visualización en Columna Principal ---
with col_main:
    # --- Tarjetas de Métricas ---
    if tipo_entrada == "Escalón":
        st.subheader("📊 Indicadores de Desempeño")
        m1, m2, m3, m4 = st.columns(4)
        
        m1.metric("Valor Final", f"{final_val:.2f}")
        
        if overshoot is not None:
            m2.metric("Sobrelanzamiento (%OS)", f"{overshoot:.1f}%")
        else:
            m2.metric("Sobrelanzamiento", "N/A")
            
        if settling_time is not None:
            m3.metric("Tiempo Asentamiento (2%)", f"{settling_time:.2f} min")
        else:
            m3.metric("T. Asentamiento", "> T.Sim")

        if periodo_osc is not None:
            m4.metric("Período Oscilación", f"{periodo_osc:.2f} min")
        else:
            m4.metric("Período Oscilación", "No aplica")
        
        st.markdown("---")

    # --- Gráficas ---
    fig = go.Figure()
    
    # Línea de Entrada
    fig.add_trace(go.Scatter(x=t, y=u, name='Entrada u(t)', 
                             line=dict(color='lightgray', dash='dash', width=2)))
    
    # Línea de Salida
    fig.add_trace(go.Scatter(x=t, y=y, name='Salida y(t)', 
                             line=dict(color='#0068C9', width=3)))

    # Decoración visual para el tiempo de asentamiento
    if tipo_entrada == "Escalón" and settling_time:
        fig.add_vline(x=settling_time, line_width=1, line_dash="dot", line_color="green", annotation_text="ts (2%)")
        fig.add_hrect(y0=final_val*0.98, y1=final_val*1.02, line_width=0, fillcolor="green", opacity=0.1, annotation_text="Banda 2%")

    fig.update_layout(
        title=f"Respuesta del Sistema: {tipo_sistema}",
        xaxis_title="Tiempo (min)",
        yaxis_title="Variable de Proceso",
        template="plotly_white",
        hovermode="x unified",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)

    # --- Ecuaciones y Ayuda ---
    with st.expander("📝 Ver Detalles Teóricos y Ecuaciones"):
        st.markdown("#### Función de Transferencia Simulada")
        if "Segundo Orden" in tipo_sistema:
            st.latex(r"G(s) = \frac{K}{\tau^2 s^2 + 2\zeta\tau s + 1}e^{-\theta s}")
            st.write("Donde:")
            st.latex(r"\omega_n = \frac{1}{\tau}, \quad \omega_d = \omega_n\sqrt{1-\zeta^2}")
            st.latex(r"Periodo = \frac{2\pi}{\omega_d}")
        else:
             st.latex(r"G(s) = \frac{K}{\tau s + 1}e^{-\theta s}")
        
        st.write(f"**Numerador:** {num}")
        st.write(f"**Denominador:** {den}")
