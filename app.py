# ====================
# APLIKASI STREAMLIT - WATER TANK SIMULATION
# ====================

import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

# ====================
# 1. KONFIGURASI & SETUP
# ====================

@dataclass
class WaterTankConfig:
    """Konfigurasi parameter water tank"""
    tank_radius: float = 1.5
    tank_height: float = 3.0
    initial_water_level: float = 0.5
    inlet_flow_rate: float = 0.05
    outlet_flow_rate: float = 0.03
    inlet_start_time: float = 0.0
    inlet_end_time: float = 3600.0
    outlet_start_time: float = 0.0
    outlet_end_time: float = 3600.0
    gravity: float = 9.81
    discharge_coefficient: float = 0.6
    simulation_time: float = 7200.0
    time_step: float = 1.0
    daily_water_demand: float = 50.0
    num_floors: int = 5
    people_per_floor: int = 100
    
    tank_volume: float = field(init=False, default=None)
    tank_area: float = field(init=False, default=None)
    max_water_level: float = field(init=False, default=None)
    
    def __post_init__(self):
        self.tank_area = np.pi * self.tank_radius ** 2
        self.tank_volume = self.tank_area * self.tank_height
        self.max_water_level = self.tank_height
        
        if self.initial_water_level > self.tank_height:
            st.warning("Peringatan: Level air awal melebihi tinggi tank!")
    
    def copy(self):
        params = {k: v for k, v in self.__dict__.items() 
                  if k not in ['tank_volume', 'tank_area', 'max_water_level']}
        new_config = WaterTankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")

# ====================
# 2. MODEL FISIKA
# ====================

class PhysicsModel:
    def __init__(self, config: WaterTankConfig):
        self.config = config
    
    def calculate_tank_area(self) -> float:
        return np.pi * self.config.tank_radius ** 2
    
    def calculate_tank_volume(self, water_level: float) -> float:
        return self.calculate_tank_area() * water_level
    
    def inlet_flow(self, t: float, water_level: float) -> float:
        if (t >= self.config.inlet_start_time and 
            t <= self.config.inlet_end_time and
            water_level < self.config.tank_height):
            return self.config.inlet_flow_rate
        return 0.0
    
    def outlet_flow(self, t: float, water_level: float) -> float:
        if (t >= self.config.outlet_start_time and 
            t <= self.config.outlet_end_time and
            water_level > 0.01):
            flow = self.config.discharge_coefficient * np.sqrt(2 * self.config.gravity * water_level)
            outlet_area = 0.01
            return flow * outlet_area
        return 0.0
    
    def water_demand_rate(self, t: float) -> float:
        daily_demand = self.config.daily_water_demand
        return daily_demand / (24 * 3600)
    
    def calculate_pressure(self, water_level: float) -> float:
        density = 1000.0
        return density * self.config.gravity * water_level

# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class DifferentialEquations:
    def __init__(self, physics_model: PhysicsModel):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray) -> np.ndarray:
        h, Q_in_cum, Q_out_cum = y
        
        q_in = self.physics.inlet_flow(t, h)
        q_out = self.physics.outlet_flow(t, h)
        q_demand = self.physics.water_demand_rate(t)
        
        total_out = q_out + q_demand
        
        tank_area = self.physics.calculate_tank_area()
        dh_dt = (q_in - total_out) / tank_area if tank_area > 0 else 0.0
        
        if h <= 0.01 and dh_dt < 0:
            dh_dt = 0.0
        if h >= self.config.tank_height and dh_dt > 0:
            dh_dt = 0.0
        
        dQin_dt = q_in
        dQout_dt = total_out
        
        return np.array([dh_dt, dQin_dt, dQout_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        return np.array([
            self.config.initial_water_level,
            0.0,
            0.0
        ])

# ====================
# 4. SIMULATOR UTAMA
# ====================

class WaterTankSimulator:
    def __init__(self, config: WaterTankConfig):
        self.config = config
        self.physics = PhysicsModel(config)
        self.equations = DifferentialEquations(self.physics)
        
        self.time_history = None
        self.water_level_history = None
        self.cumulative_inflow_history = None
        self.cumulative_outflow_history = None
        self.results = None
    
    def run_simulation(self) -> Dict:
        t_span = (0, self.config.simulation_time)
        t_eval = np.arange(0, self.config.simulation_time, self.config.time_step)
        
        y0 = self.equations.get_initial_conditions()
        
        solution = solve_ivp(
            fun=self.equations.system_equations,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9,
            dense_output=True
        )
        
        self.time_history = solution.t / 60.0
        self.water_level_history = solution.y[0]
        self.cumulative_inflow_history = solution.y[1]
        self.cumulative_outflow_history = solution.y[2]
        
        self.results = self._calculate_metrics()
        
        return self.results
    
    def _calculate_metrics(self) -> Dict:
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        tank_area = self.physics.calculate_tank_area()
        
        metrics = {
            'time_to_full': self._get_time_to_level(self.config.tank_height),
            'time_to_empty': self._get_time_to_level(0.05),
            'max_water_level': np.max(self.water_level_history),
            'min_water_level': np.min(self.water_level_history),
            'avg_water_level': np.mean(self.water_level_history),
            'final_water_level': self.water_level_history[-1],
            'max_volume': np.max(self.water_level_history) * tank_area,
            'min_volume': np.min(self.water_level_history) * tank_area,
            'total_inflow': self.cumulative_inflow_history[-1],
            'total_outflow': self.cumulative_outflow_history[-1],
            'water_utilization': self._calculate_utilization(),
            'overflow_events': self._count_overflow_events(),
            'shortage_events': self._count_shortage_events()
        }
        
        return metrics
    
    def _get_time_to_level(self, target_level: float) -> Optional[float]:
        indices = np.where(self.water_level_history >= target_level)[0]
        if len(indices) > 0:
            return self.time_history[indices[0]]
        return None
    
    def _calculate_utilization(self) -> float:
        avg_level = np.mean(self.water_level_history)
        return (avg_level / self.config.tank_height) * 100.0
    
    def _count_overflow_events(self) -> int:
        overflow = self.water_level_history >= self.config.tank_height * 0.95
        return np.sum(np.diff(overflow.astype(int)) == 1)
    
    def _count_shortage_events(self) -> int:
        shortage = self.water_level_history <= self.config.tank_height * 0.1
        return np.sum(np.diff(shortage.astype(int)) == 1)

# ====================
# 5. VISUALISASI DENGAN PLOTLY
# ====================

class PlotlyVisualization:
    @staticmethod
    def plot_water_level_profile(simulator: WaterTankSimulator):
        fig = go.Figure()
        
        time = simulator.time_history
        level = simulator.water_level_history
        config = simulator.config
        
        fig.add_trace(go.Scatter(
            x=time, 
            y=level,
            mode='lines',
            name='Level Air',
            line=dict(color='blue', width=3),
            hovertemplate='Waktu: %{x:.1f} menit <br>Level: %{y:.2f}m <extra></extra>'
        ))
        
        fig.add_hline(y=config.tank_height, line_dash="dash", 
                     line_color="red", opacity=0.7,
                     annotation_text=f"Kapasitas Maks ({config.tank_height}m)")
        
        fig.add_hline(y=config.tank_height * 0.8, line_dash="dot", 
                     line_color="green", opacity=0.6,
                     annotation_text="80% Kapasitas")
        
        fig.add_hline(y=config.tank_height * 0.4, line_dash="dot", 
                     line_color="orange", opacity=0.6,
                     annotation_text="40% Kapasitas")
        
        fig.add_hrect(y0=config.tank_height * 0.4, y1=config.tank_height * 0.8,
                     fillcolor="green", opacity=0.1, line_width=0,
                     annotation_text="Zona Optimal")
        
        fig.update_layout(
            title=dict(text='Profil Level Air dalam Tank',
                      font=dict(size=20, family="Arial, sans-serif", color="darkblue")),
            xaxis_title="Waktu (menit)",
            yaxis_title="Level Air (meter)",
            hovermode="x unified",
            showlegend=True,
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_quality_metrics(simulator: WaterTankSimulator):
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Akumulasi Inflow/Outflow', 
                           'Persentase Kapasitas Tank',
                           'Diagram Fase Operasi', 
                           'Keseimbangan Laju Aliran'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        time = simulator.time_history
        
        # Plot 1: Cumulative inflow/outflow
        fig.add_trace(
            go.Scatter(x=time, y=simulator.cumulative_inflow_history,
                      mode='lines', name='Inflow',
                      line=dict(color='green', width=2.5)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=time, y=simulator.cumulative_outflow_history,
                      mode='lines', name='Outflow',
                      line=dict(color='red', width=2.5)),
            row=1, col=1
        )
        
        # Plot 2: Water level percentage
        level_pct = (simulator.water_level_history / simulator.config.tank_height) * 100
        fig.add_trace(
            go.Scatter(x=time, y=level_pct,
                      mode='lines', name='Kapasitas',
                      line=dict(color='purple', width=2.5)),
            row=1, col=2
        )
        fig.add_hline(y=80, line_dash="dash", line_color="green", 
                     opacity=0.7, row=1, col=2)
        fig.add_hline(y=40, line_dash="dash", line_color="orange", 
                     opacity=0.7, row=1, col=2)
        
        # Plot 3: Phase diagram
        PlotlyVisualization._plot_phase_diagram(simulator, fig, row=2, col=1)
        
        # Plot 4: Flow rate balance
        PlotlyVisualization._plot_flow_balance(simulator, fig, row=2, col=2)
        
        fig.update_layout(height=800, showlegend=True, 
                         hovermode="x unified", template="plotly_white")
        
        return fig
    
    @staticmethod
    def _plot_phase_diagram(simulator: WaterTankSimulator, fig, row, col):
        time = simulator.time_history
        level = simulator.water_level_history
        config = simulator.config
        
        phases = []
        for h in level:
            if h < config.tank_height * 0.1:
                phases.append(0)
            elif h < config.tank_height * 0.4:
                phases.append(1)
            elif h < config.tank_height * 0.8:
                phases.append(2)
            elif h < config.tank_height * 0.95:
                phases.append(3)
            else:
                phases.append(4)
        
        phase_colors = ['red', 'orange', 'lightgreen', 'yellow', 'darkorange']
        phase_names = ['Kritis', 'Rendah', 'Optimal', 'Tinggi', 'Penuh']
        
        current_phase = phases[0]
        start_idx = 0
        
        for i, phase in enumerate(phases[1:], 1):
            if phase != current_phase or i == len(phases) - 1:
                fig.add_trace(
                    go.Scatter(
                        x=[time[start_idx], time[i-1], time[i-1], time[start_idx]],
                        y=[0, 0, 100, 100],
                        fill='toself',
                        fillcolor=phase_colors[current_phase],
                        opacity=0.4,
                        line=dict(width=0),
                        name=phase_names[current_phase],
                        showlegend=False,
                        hoverinfo='text',
                        text=f'{phase_names[current_phase]}<br>{time[start_idx]:.1f} - {time[i-1]:.1f} menit'
                    ),
                    row=row, col=col
                )
                
                mid_time = (time[start_idx] + time[i-1]) / 2
                fig.add_annotation(
                    x=mid_time, y=50,
                    text=phase_names[current_phase],
                    showarrow=False,
                    textangle=90,
                    font=dict(size=10, color='black'),
                    row=row, col=col
                )
                
                current_phase = phase
                start_idx = i
    
    @staticmethod
    def _plot_flow_balance(simulator: WaterTankSimulator, fig, row, col):
        time = simulator.time_history
        config = simulator.config
        
        inflow_rate = np.zeros_like(time)
        outflow_rate = np.zeros_like(time)
        
        for i, t in enumerate(time * 60):
            inflow_rate[i] = simulator.physics.inlet_flow(t, simulator.water_level_history[i])
            outflow_rate[i] = simulator.physics.outlet_flow(t, simulator.water_level_history[i])
        
        fig.add_trace(
            go.Scatter(x=time, y=inflow_rate * 1000,
                      mode='lines', name='Inflow (L/s)',
                      line=dict(color='green', width=2)),
            row=row, col=col
        )
        fig.add_trace(
            go.Scatter(x=time, y=outflow_rate * 1000,
                      mode='lines', name='Outflow (L/s)',
                      line=dict(color='red', width=2)),
            row=row, col=col
        )
    
    @staticmethod
    def plot_comparison_chart(simulators: List[WaterTankSimulator], 
                              labels: List[str]):
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Perbandingan Level Air', 
                           'Perbandingan Kapasitas Tank',
                           'Perbandingan Volume Kumulatif', 
                           'Perbandingan Metrik Kinerja'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, sim in enumerate(simulators):
            fig.add_trace(
                go.Scatter(x=sim.time_history, y=sim.water_level_history,
                          mode='lines', name=labels[i],
                          line=dict(color=colors[i % len(colors)], width=2)),
                row=1, col=1
            )
        
        for i, sim in enumerate(simulators):
            level_pct = (sim.water_level_history / sim.config.tank_height) * 100
            fig.add_trace(
                go.Scatter(x=sim.time_history, y=level_pct,
                          mode='lines', name=labels[i],
                          line=dict(color=colors[i % len(colors)], width=2),
                          showlegend=False),
                row=1, col=2
            )
        
        for i, sim in enumerate(simulators):
            fig.add_trace(
                go.Scatter(x=sim.time_history, y=sim.cumulative_inflow_history,
                          mode='lines', name=labels[i],
                          line=dict(color=colors[i % len(colors)], width=2),
                          showlegend=False),
                row=2, col=1
            )
        
        metrics = ['water_utilization', 'max_water_level', 'total_inflow', 'total_outflow']
        metric_labels = ['Utilisasi (%)', 'Level Maks (m)', 'Total Inflow (m³)', 'Total Outflow (m³)']
        
        for i, sim in enumerate(simulators):
            values = [sim.results[metric] for metric in metrics]
            values = [0 if v is None else v for v in values]
            
            fig.add_trace(
                go.Bar(name=labels[i], x=metric_labels, y=values,
                      marker_color=colors[i % len(colors)],
                      opacity=0.7, showlegend=False),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=True, barmode='group',
                         hovermode="closest", template="plotly_white")
        
        return fig

# ====================
# 6. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    st.sidebar.title("⚙️ Parameter Water Tank")
    
    st.sidebar.subheader("Parameter Tank")
    tank_radius = st.sidebar.slider("Radius Tank (m)", 0.5, 5.0, 1.5, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tank (m)", 1.0, 10.0, 3.0, 0.5)
    initial_water_level = st.sidebar.slider("Level Air Awal (m)", 0.0, 10.0, 0.5, 0.1)
    
    st.sidebar.subheader("Parameter Inlet")
    inlet_flow_rate = st.sidebar.slider("Laju Inflow (m³/s)", 0.01, 0.2, 0.05, 0.01)
    
    st.sidebar.subheader("Parameter Outlet")
    outlet_flow_rate = st.sidebar.slider("Laju Outflow (m³/s)", 0.01, 0.1, 0.03, 0.01)
    
    st.sidebar.subheader("Parameter Kebutuhan")
    daily_water_demand = st.sidebar.slider("Kebutuhan Air Harian (m³)", 10.0, 200.0, 50.0, 5.0)
    num_floors = st.sidebar.slider("Jumlah Lantai", 1, 20, 5, 1)
    
    st.sidebar.subheader("Parameter Simulasi")
    simulation_time = st.sidebar.slider("Waktu Simulasi (menit)", 30, 360, 120, 10)
    
    config = WaterTankConfig(
        tank_radius=tank_radius,
        tank_height=tank_height,
        initial_water_level=initial_water_level,
        inlet_flow_rate=inlet_flow_rate,
        outlet_flow_rate=outlet_flow_rate,
        daily_water_demand=daily_water_demand,
        num_floors=num_floors,
        simulation_time=float(simulation_time) * 60
    )
    
    return config

def display_results(simulator, results):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Level Air Akhir", 
                 f"{results['final_water_level']:.2f} m",
                 delta=None)
        st.metric("Level Maksimum", f"{results['max_water_level']:.2f} m")
    
    with col2:
        st.metric("Utilisasi Tank", f"{results['water_utilization']:.1f} %")
        st.metric("Level Minimum", f"{results['min_water_level']:.2f} m")
    
    with col3:
        st.metric("Total Inflow", f"{results['total_inflow']:.2f} m³")
        st.metric("Total Outflow", f"{results['total_outflow']:.2f} m³")
    
    with col4:
        st.metric("Event Overflow", f"{results['overflow_events']}")
        st.metric("Event Shortage", f"{results['shortage_events']}")

def main():
    st.set_page_config(
        page_title="Simulasi Water Tank",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("💧 Simulasi Kontinu Sistem Water Tank")
    st.markdown("""
    Aplikasi ini mensimulasikan sistem distribusi air asrama menggunakan model fisika kontinu.
    Sesuaikan parameter di sidebar dan lihat hasil simulasi secara real-time.
    """)
    
    config = create_sidebar()
    
    with st.spinner("Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config)
        results = simulator.run_simulation()
    
    st.success("✅ Simulasi selesai!")
    display_results(simulator, results)
    
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Profil Level", "📊 Metrik Kualitas", 
                                       "🔍 Analisis Sensitivitas", "📋 Data"])
    
    with tab1:
        st.subheader("Profil Level Air dalam Tank")
        fig_temp = PlotlyVisualization.plot_water_level_profile(simulator)
        st.plotly_chart(fig_temp, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Informasi Tank")
            tank_info = {
                "Volume Total": f"{config.tank_volume:.2f} m³",
                "Luas Penampang": f"{config.tank_area:.2f} m²",
                "Tinggi Tank": f"{config.tank_height} m",
                "Radius Tank": f"{config.tank_radius} m"
            }
            for info, value in tank_info.items():
                st.info(f"**{info}**: {value}")
    
    with tab2:
        st.subheader("Metrik Kualitas Sistem")
        fig_quality = PlotlyVisualization.plot_quality_metrics(simulator)
        st.plotly_chart(fig_quality, use_container_width=True)
        
        st.subheader("Evaluasi Kinerja")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            utilization_score = min(results['water_utilization'] / 100.0, 1.0)
            st.progress(utilization_score, text=f"Utilisasi: {results['water_utilization']:.1f}%")
            if results['water_utilization'] >= 60:
                st.success("✅ Utilisasi optimal")
            elif results['water_utilization'] >= 40:
                st.warning("⚠️ Utilisasi sedang")
            else:
                st.error("❌ Utilisasi rendah")
        
        with col2:
            if results['overflow_events'] == 0:
                st.success("✅ Tidak ada overflow")
            else:
                st.warning(f"⚠️ {results['overflow_events']} event overflow")
        
        with col3:
            if results['shortage_events'] == 0:
                st.success("✅ Tidak ada shortage")
            else:
                st.error(f"❌ {results['shortage_events']} event shortage")
    
    with tab3:
        st.subheader("Analisis Sensitivitas Parameter")
        
        param_options = {
            "Laju Inflow": "inlet_flow_rate",
            "Laju Outflow": "outlet_flow_rate",
            "Tinggi Tank": "tank_height",
            "Kebutuhan Air": "daily_water_demand"
        }
        
        selected_param = st.selectbox(
            "Pilih parameter untuk analisis sensitivitas:",
            list(param_options.keys())
        )
        
        param_name = param_options[selected_param]
        
        if param_name == "inlet_flow_rate":
            values = [0.03, 0.04, 0.05, 0.06, 0.07]
        elif param_name == "outlet_flow_rate":
            values = [0.02, 0.03, 0.04, 0.05, 0.06]
        elif param_name == "tank_height":
            values = [2.0, 2.5, 3.0, 3.5, 4.0]
        else:
            values = [30, 40, 50, 60, 70]
        
        if st.button("Jalankan Analisis Sensitivitas", type="primary"):
            with st.spinner(f"Menjalankan analisis untuk {selected_param}..."):
                analysis_data = []
                
                for value in values:
                    test_config = config.copy()
                    test_config.update_parameter(param_name, value)
                    test_sim = WaterTankSimulator(test_config)
                    test_results = test_sim.run_simulation()
                    
                    analysis_data.append({
                        'Nilai': value,
                        'Utilisasi (%)': test_results['water_utilization'],
                        'Level Maks (m)': test_results['max_water_level'],
                        'Total Inflow (m³)': test_results['total_inflow'],
                        'Event Shortage': test_results['shortage_events']
                    })
                
                df_analysis = pd.DataFrame(analysis_data)
                
                st.dataframe(df_analysis.style.format({
                    'Utilisasi (%)': '{:.1f}',
                    'Level Maks (m)': '{:.2f}',
                    'Total Inflow (m³)': '{:.2f}'
                }), use_container_width=True)
                
                fig_sens = go.Figure()
                
                for metric, color in [('Utilisasi (%)', 'green'), 
                                      ('Level Maks (m)', 'blue')]:
                    fig_sens.add_trace(go.Scatter(
                        x=df_analysis['Nilai'],
                        y=df_analysis[metric],
                        mode='lines+markers',
                        name=metric,
                        line=dict(color=color, width=2)
                    ))
                
                fig_sens.update_layout(
                    title=f"Sensitivitas {selected_param}",
                    xaxis_title=selected_param,
                    yaxis_title="Nilai Metrik",
                    hovermode="x unified",
                    template="plotly_white",
                    height=500
                )
                
                st.plotly_chart(fig_sens, use_container_width=True)
    
    with tab4:
        st.subheader("Data Simulasi")
        
        data = {
            'Waktu (menit)': simulator.time_history,
            'Level Air (m)': simulator.water_level_history,
            'Inflow Kumulatif (m³)': simulator.cumulative_inflow_history,
            'Outflow Kumulatif (m³)': simulator.cumulative_outflow_history
        }
        
        df = pd.DataFrame(data)
        
        st.dataframe(df.style.format({
            'Waktu (menit)': '{:.1f}',
            'Level Air (m)': '{:.2f}',
            'Inflow Kumulatif (m³)': '{:.2f}',
            'Outflow Kumulatif (m³)': '{:.2f}'
        }), use_container_width=True, height=400)
        
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name="hasil_simulasi_water_tank.csv",
            mime="text/csv"
        )
        
        with st.expander("📋 Parameter Simulasi Lengkap"):
            param_dict = {
                "Radius Tank": f"{config.tank_radius} m",
                "Tinggi Tank": f"{config.tank_height} m",
                "Level Awal": f"{config.initial_water_level} m",
                "Laju Inflow": f"{config.inlet_flow_rate} m³/s",
                "Laju Outflow": f"{config.outlet_flow_rate} m³/s",
                "Kebutuhan Harian": f"{config.daily_water_demand} m³",
                "Jumlah Lantai": f"{config.num_floors}",
                "Waktu Simulasi": f"{config.simulation_time / 60:.0f} menit"
            }
            
            for param, value in param_dict.items():
                st.write(f"**{param}:** {value}")
    
    st.markdown("---")

if __name__ == "__main__":
    main()