"""
========================================================================================================
SAN MARCOS BICYCLE SAFETY COMMAND CENTER
========================================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import networkx as nx
import xgboost as xgb
import json
import plotly.graph_objects as go
import plotly.express as px
import folium
from folium import plugins
from streamlit_folium import folium_static
from shapely.geometry import LineString, MultiLineString, Point
import warnings
import os
warnings.filterwarnings('ignore')

# ===========================================================================================
# PAGE CONFIGURATION
# ===========================================================================================
st.set_page_config(
    page_title="San Marcos Bicycle Safety",
    page_icon="🚴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS with Better Visibility
st.markdown("""
<style>
    .main {background-color: #f0f2f6;}
    .stMetric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px; 
        border-radius: 10px; 
        box-shadow: 0 4px 6px rgba(0,0,0,0.15);
        color: white;
    }
    .stMetric label {color: rgba(255,255,255,0.95) !important; font-weight: 600;}
    .stMetric [data-testid="stMetricValue"] {color: white !important; font-size: 28px !important;}
    .stMetric [data-testid="stMetricDelta"] {color: rgba(255,255,255,0.9) !important;}
    h1, h2, h3 {
        font-family: 'Inter', -apple-system, sans-serif; 
        font-weight: 700;
        color: #1a1a1a;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    .stDataFrame {
        border: 2px solid #667eea;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ===========================================================================================
# HELPER FUNCTIONS
# ===========================================================================================
def extract_coords(geometry):
    """Extract coordinate list from LineString or MultiLineString"""
    if geometry is None:
        return []
    if isinstance(geometry, LineString):
        return list(geometry.coords)
    elif isinstance(geometry, MultiLineString):
        coords = []
        for line in geometry.geoms:
            coords.extend(list(line.coords))
        return coords
    return []

def get_risk_color(csi_value):
    """Return hex color based on CSI value"""
    if csi_value < 25:
        return '#00d9ff'  # Cyan
    elif csi_value < 50:
        return '#ffd700'  # Gold
    elif csi_value < 75:
        return '#ff8c00'  # Dark Orange
    else:
        return '#ff1744'  # Hot Red

# ===========================================================================================
# DATA LOADING
# ===========================================================================================
@st.cache_resource
def load_all_data():
    """Load geospatial data, ML model, and metadata"""
    
    required_files = {
        'geojson': 'san_marcos_analyzed.geojson',
        'model': 'safety_predictor.json',
        'meta': 'safety_predictor_meta.json'
    }
    
    missing_files = [f for f in required_files.values() if not os.path.exists(f)]
    
    if missing_files:
        return None, None, None, None, missing_files
    
    try:
        gdf = gpd.read_file('san_marcos_analyzed.geojson')
        
        model = xgb.Booster()
        model.load_model('safety_predictor.json')
        
        with open('safety_predictor_meta.json', 'r') as f:
            meta = json.load(f)
        
        # Build NetworkX graph
        G = nx.Graph()
        for idx, row in gdf.iterrows():
            if row.geometry:
                coords = extract_coords(row.geometry)
                for i in range(len(coords) - 1):
                    G.add_edge(
                        coords[i], coords[i+1],
                        weight=row.get('CSI', 50),
                        road_name=row.get('road_name', 'Unknown'),
                        lts=row.get('LTS_Score', 2),
                        centrality=row.get('centrality_score', 0)
                    )
        
        return gdf, model, meta, G, None
        
    except Exception as e:
        return None, None, None, None, [str(e)]

# Load data
gdf, model, meta, G, errors = load_all_data()

if gdf is None:
    st.error("**Data Loading Error**")
    for error in errors:
        st.write(f"  • {error}")
    st.stop()

# ===========================================================================================
# SIDEBAR NAVIGATION
# ===========================================================================================
st.sidebar.title("🚴 Navigation")

page = st.sidebar.radio(
    "Select Analysis",
    [
        "Executive Summary",
        "Network Topology",
        "Predictive Modeling"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Network Stats")
st.sidebar.metric("Total Segments", f"{len(gdf):,}")
st.sidebar.metric("Average CSI", f"{gdf['CSI'].mean():.1f}")
st.sidebar.metric("Critical Segments", f"{(gdf['CSI'] > 75).sum()}")

# ===========================================================================================
# PAGE 1: EXECUTIVE SUMMARY
# ===========================================================================================
if page == "Executive Summary":
    st.title("🚲 San Marcos Bicycle Network Safety Analysis")
    st.markdown("### Executive Dashboard")
    
    # Key Metrics with Better Colors
    col1, col2, col3, col4 = st.columns(4)
    
    avg_risk = gdf['CSI'].mean()
    critical_miles = gdf[gdf['CSI'] > 75].length.sum() / 5280
    high_centrality = (gdf['centrality_score'] > gdf['centrality_score'].quantile(0.90)).sum()
    
    with col1:
        st.metric("Average Risk", f"{avg_risk:.1f}/100", delta=f"{avg_risk - 50:.1f} vs Target", delta_color="inverse")
    
    with col2:
        st.metric("Critical Miles", f"{critical_miles:.2f} mi", delta="High Priority")
    
    with col3:
        st.metric("Network Bottlenecks", f"{high_centrality}", delta="Top 10%")
    
    with col4:
        st.metric("Stress Transitions", f"{gdf['stress_cliff'].sum()}", delta="Danger Zones")
    
    st.markdown("---")
    
    # KILLER MAP: Heatmap with Index
    st.subheader("🗺️ Network Risk Analysis - Interactive Heatmap")
    
    gdf_map = gdf.to_crs(epsg=4326)
    
    # Extract points with risk data
    points_data = []
    for idx, row in gdf_map.iterrows():
        if row.geometry:
            centroid = row.geometry.centroid
            points_data.append({
                'lat': centroid.y,
                'lon': centroid.x,
                'csi': row['CSI'],
                'road': row.get('road_name', 'Unknown'),
                'lts': row.get('LTS_Score', 2),
                'speed': row.get('speed_limit_mph', 'N/A')
            })
    
    points_df = pd.DataFrame(points_data)
    
    # Create map with real street base
    m = folium.Map(
        location=[29.8833, -97.9414],
        zoom_start=13,
        tiles='OpenStreetMap',
        control_scale=True
    )
    
    # Add heatmap layer (weighted by CSI)
    heat_data = [[point['lat'], point['lon'], point['csi']/100] for idx, point in points_df.iterrows()]
    
    plugins.HeatMap(
        heat_data,
        radius=18,
        blur=25,
        max_zoom=13,
        gradient={
            0.0: '#00d9ff',  # Cyan (Low)
            0.35: '#ffd700', # Gold (Moderate)
            0.6: '#ff8c00',  # Orange (High)
            1.0: '#ff1744'   # Red (Critical)
        }
    ).add_to(m)
    
    # Add indexed circle markers for critical roads (CSI > 60)
    critical_points = points_df[points_df['csi'] > 60].reset_index(drop=True)
    
    for idx, point in critical_points.iterrows():
        color = get_risk_color(point['csi'])
        
        # Add numbered marker
        folium.Marker(
            location=[point['lat'], point['lon']],
            popup=f"""<div style='font-size: 13px;'>
                <b>#{idx+1}: {point['road']}</b><br>
                <span style='color: {color}; font-weight: bold;'>Risk: {point['csi']:.1f}</span><br>
                LTS: {point['lts']} | Speed: {point['speed']} mph
            </div>""",
            icon=folium.DivIcon(html=f"""
                <div style='
                    background-color: {color};
                    border: 3px solid white;
                    border-radius: 50%;
                    width: 30px;
                    height: 30px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: bold;
                    color: white;
                    font-size: 14px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.4);
                '>{idx+1}</div>
            """)
        ).add_to(m)
    
    # Professional Legend
    legend_html = """
    <div style="position: fixed; bottom: 50px; left: 50px; 
                background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(240,240,240,0.95) 100%);
                border: 3px solid #667eea; border-radius: 10px; padding: 15px; z-index: 9999;
                box-shadow: 0 4px 8px rgba(0,0,0,0.2);">
        <p style="margin: 0; font-weight: bold; font-size: 16px; color: #1a1a1a;">Risk Level</p>
        <p style="margin: 8px 0;"><span style="color: #00d9ff; font-size: 20px;">●</span> <b>Low</b> (0-25)</p>
        <p style="margin: 8px 0;"><span style="color: #ffd700; font-size: 20px;">●</span> <b>Moderate</b> (25-50)</p>
        <p style="margin: 8px 0;"><span style="color: #ff8c00; font-size: 20px;">●</span> <b>High</b> (50-75)</p>
        <p style="margin: 8px 0;"><span style="color: #ff1744; font-size: 20px;">●</span> <b>Critical</b> (75-100)</p>
        <hr style="margin: 10px 0; border: 1px solid #ddd;">
        <p style="margin: 0; font-size: 13px; color: #666;"><b>Numbered markers</b> show critical segments (CSI > 60)</p>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Add layer control
    folium.LayerControl().add_to(m)
    plugins.Fullscreen().add_to(m)
    
    folium_static(m, width=1400, height=650)
    
    st.markdown("---")
    
    # Index Table for Critical Segments
    st.subheader("🔢 Critical Segment Index")
    
    if len(critical_points) > 0:
        index_data = {
            'Index': [f"#{i+1}" for i in range(len(critical_points))],
            'Road Name': critical_points['road'].values,
            'Risk Score': critical_points['csi'].values,
            'LTS': critical_points['lts'].values,
            'Speed (mph)': critical_points['speed'].values
        }
        
        index_df = pd.DataFrame(index_data)
        
        st.dataframe(
            index_df.style.background_gradient(cmap='RdYlGn_r', subset=['Risk Score'])
                          .format({'Risk Score': '{:.1f}'}),
            use_container_width=True,
            hide_index=True,
            height=400
        )
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Risk Distribution")
        
        risk_bins = pd.cut(gdf['CSI'], bins=[0, 25, 50, 75, 100], 
                          labels=['Low', 'Moderate', 'High', 'Critical'])
        risk_counts = risk_bins.value_counts()
        
        fig = go.Figure(data=[go.Bar(
            x=risk_counts.index,
            y=risk_counts.values,
            marker_color=['#00d9ff', '#ffd700', '#ff8c00', '#ff1744'],
            text=risk_counts.values,
            textposition='auto',
            textfont=dict(size=14, color='white', family='Arial Black')
        )])
        
        fig.update_layout(
            title=dict(text="Segments by Risk Category", font=dict(size=18, color='#1a1a1a')),
            xaxis_title="Risk Level",
            yaxis_title="Number of Segments",
            showlegend=False,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📈 CSI Distribution")
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=gdf['CSI'],
            nbinsx=30,
            marker_color='#667eea',
            opacity=0.8
        ))
        
        fig.add_vline(
            x=gdf['CSI'].mean(),
            line_dash="dash",
            line_color="#ff1744",
            line_width=3,
            annotation_text=f"Mean: {gdf['CSI'].mean():.1f}",
            annotation_font_size=14
        )
        
        fig.update_layout(
            title=dict(text="CSI Distribution", font=dict(size=18, color='#1a1a1a')),
            xaxis_title="Composite Safety Index",
            yaxis_title="Frequency",
            showlegend=False,
            height=400,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        st.plotly_chart(fig, use_container_width=True)

# ===========================================================================================
# PAGE 2: NETWORK TOPOLOGY
# ===========================================================================================
elif page == "Network Topology":
    st.title("🕸️ Network Topology Analysis")
    st.markdown("### Interactive Graph Visualization")
    
    # Network Stats in Cards
    col1, col2, col3, col4 = st.columns(4)
    
    components = list(nx.connected_components(G))
    largest_comp = max(components, key=len)
    
    with col1:
        st.metric("Graph Nodes", f"{G.number_of_nodes():,}")
    
    with col2:
        st.metric("Graph Edges", f"{G.number_of_edges():,}")
    
    with col3:
        st.metric("Network Density", f"{nx.density(G):.4f}")
    
    with col4:
        st.metric("Components", f"{len(components)}")
    
    st.markdown("---")
    
    # Interactive Network Graph with Plotly
    st.subheader("🌐 Interactive Network Graph")
    st.markdown("*Hover over nodes to see details. Node size = betweenness centrality. Color = risk level.*")
    
    # Sample for performance
    if G.number_of_nodes() > 300:
        sample_nodes = sorted(list(G.nodes()), key=lambda n: G.degree(n), reverse=True)[:300]
        G_viz = G.subgraph(sample_nodes)
        st.info(f"Showing top 300 most connected nodes (out of {G.number_of_nodes():,} total)")
    else:
        G_viz = G
    
    # Layout
    pos = nx.spring_layout(G_viz, iterations=50, seed=42, k=0.5)
    
    # Calculate metrics
    bc = nx.betweenness_centrality(G_viz, weight='weight', normalized=True)
    
    # Get edge data
    edge_trace = []
    for edge in G_viz.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        
        risk = edge[2].get('weight', 50)
        color = get_risk_color(risk)
        
        edge_trace.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(width=1.5, color=color),
                hoverinfo='none',
                showlegend=False,
                opacity=0.6
            )
        )
    
    # Node data
    node_x = []
    node_y = []
    node_text = []
    node_size = []
    node_color = []
    
    for node in G_viz.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        # Get node info
        centrality = bc[node]
        
        # Get average risk of connected edges
        connected_edges = G_viz.edges(node, data=True)
        if connected_edges:
            avg_risk = np.mean([e[2].get('weight', 50) for e in connected_edges])
        else:
            avg_risk = 50
        
        node_text.append(f"Centrality: {centrality:.6f}<br>Avg Risk: {avg_risk:.1f}<br>Degree: {G_viz.degree(node)}")
        node_size.append(max(10, centrality * 500 + 10))
        node_color.append(avg_risk)
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        marker=dict(
            size=node_size,
            color=node_color,
            colorscale=[
                [0, '#00d9ff'],
                [0.35, '#ffd700'],
                [0.6, '#ff8c00'],
                [1.0, '#ff1744']
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text="Avg Risk", font=dict(size=14)),
                thickness=15,
                len=0.7,
                x=1.02
            ),
            line=dict(color='white', width=2)
        ),
        text=node_text,
        hoverinfo='text',
        showlegend=False
    )
    
    # Create figure
    fig = go.Figure(data=edge_trace + [node_trace])
    
    fig.update_layout(
        title=dict(text="Network Topology with Risk-Weighted Edges", font=dict(size=20, color='#1a1a1a')),
        showlegend=False,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=700,
        plot_bgcolor='rgba(240,242,246,1)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Critical Bottlenecks
    st.subheader("🚨 Critical Network Bottlenecks")
    
    important = gdf[gdf['centrality_score'] > 0].copy()
    
    critical_bottlenecks = important[
        (important['centrality_score'] >= important['centrality_score'].quantile(0.75)) &
        (important['CSI'] > 60)
    ].sort_values('CSI', ascending=False).head(15)
    
    if len(critical_bottlenecks) > 0:
        display_data = {
            'Road Name': critical_bottlenecks['road_name'].values,
            'Risk Score': critical_bottlenecks['CSI'].values,
            'LTS': critical_bottlenecks['LTS_Score'].values,
            'Speed (mph)': critical_bottlenecks['speed_limit_mph'].values,
            'Centrality': critical_bottlenecks['centrality_score'].values
        }
        
        display_df = pd.DataFrame(display_data)
        
        st.dataframe(
            display_df.style.background_gradient(cmap='RdYlGn_r', subset=['Risk Score'])
                            .background_gradient(cmap='Blues', subset=['Centrality'])
                            .format({
                                'Risk Score': '{:.1f}', 
                                'Speed (mph)': '{:.0f}',
                                'Centrality': '{:.6f}'
                            }),
            use_container_width=True,
            hide_index=True,
            height=500
        )

# ===========================================================================================
# PAGE 3: PREDICTIVE MODELING
# ===========================================================================================
elif page == "Predictive Modeling":
    st.title("🔮 Predictive Modeling")
    st.markdown("### XGBoost Infrastructure Impact Simulator")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("**Select Target Street**")
        
        risky = gdf[gdf['CSI'] > 50].sort_values('CSI', ascending=False)
        street_names = sorted(risky['road_name'].unique())
        
        selected_street = st.selectbox("Street Name", street_names)
        
        street_data = risky[risky['road_name'] == selected_street].iloc[0]
        
        st.markdown("---")
        st.markdown("**Current Conditions**")
        
        st.metric("Risk Score", f"{street_data['CSI']:.1f}", delta="Critical" if street_data['CSI'] > 75 else "High")
        st.metric("LTS Score", f"{street_data['LTS_Score']}")
        st.metric("Speed Limit", f"{street_data['speed_limit_mph']:.0f} mph")
        st.metric("Lanes", f"{street_data['number_of_lanes']:.0f}")
    
    with col2:
        st.markdown("**Intervention Controls**")
        
        col_a, col_b = st.columns(2)
        
        with col_a:
            new_speed = st.slider("Speed Limit (mph)", 15, 60, int(street_data['speed_limit_mph']), 5)
            new_lanes = st.slider("Number of Lanes", 1, 6, int(street_data.get('number_of_lanes', 2)))
        
        with col_b:
            facility_options = ['Protected Lane', 'Dedicated Lane', 'Shared Use Path', 'Sharrow']
            new_facility = st.selectbox("Bicycle Infrastructure", facility_options)
            has_sidewalk = st.checkbox("Include Sidewalk", value=bool(street_data.get('has_sidewalk', 0)))
        
        if st.button("🚀 Run Prediction", type="primary", use_container_width=True):
            # Prepare input
            input_data = pd.DataFrame([street_data.copy()])
            input_data['speed_limit_mph'] = new_speed
            input_data['number_of_lanes'] = new_lanes
            input_data['has_sidewalk'] = int(has_sidewalk)
            
            # Reset facility encoding
            for col in meta['features']:
                if col.startswith('fac_'):
                    input_data[col] = 0
            
            fac_col = f"fac_{new_facility}"
            if fac_col in meta['features']:
                input_data[fac_col] = 1
            
            X_new = input_data[meta['features']]
            
            # Predict
            dmatrix = xgb.DMatrix(X_new)
            predicted_csi = model.predict(dmatrix)[0]
            
            st.markdown("---")
            
            col_x, col_y, col_z = st.columns(3)
            
            delta = predicted_csi - street_data['CSI']
            
            with col_x:
                st.metric("Baseline CSI", f"{street_data['CSI']:.1f}")
            
            with col_y:
                st.metric("Predicted CSI", f"{predicted_csi:.1f}", delta=f"{delta:.1f}")
            
            with col_z:
                if predicted_csi < 25:
                    st.success("✅ Low Risk")
                elif predicted_csi < 50:
                    st.info("ℹ️ Moderate Risk")
                elif predicted_csi < 75:
                    st.warning("⚠️ High Risk")
                else:
                    st.error("🚨 Critical Risk")
            
            # Comparison chart
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=['Current', 'Predicted'],
                y=[street_data['CSI'], predicted_csi],
                marker=dict(
                    color=[get_risk_color(street_data['CSI']), get_risk_color(predicted_csi)],
                    line=dict(color='white', width=2)
                ),
                text=[f"{street_data['CSI']:.1f}", f"{predicted_csi:.1f}"],
                textposition='auto',
                textfont=dict(size=16, color='white', family='Arial Black')
            ))
            
            fig.add_hline(y=25, line_dash="dash", line_color="#00d9ff", line_width=2, annotation_text="Safe Threshold")
            fig.add_hline(y=75, line_dash="dash", line_color="#ff1744", line_width=2, annotation_text="Critical Threshold")
            
            fig.update_layout(
                title=dict(text=f"Impact Assessment: {selected_street}", font=dict(size=18)),
                yaxis_title="Composite Safety Index",
                showlegend=False,
                height=450,
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            
            st.plotly_chart(fig, use_container_width=True)

# ===========================================================================================
# FOOTER
# ===========================================================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            border-radius: 10px; color: white;'>
    <p style='font-size: 18px; font-weight: bold; margin: 0;'>San Marcos Bicycle Safety Analysis</p>
    <p style='font-size: 14px; margin: 5px 0;'>Graph Intelligence • XGBoost ML • Interactive GIS</p>
</div>
""", unsafe_allow_html=True)