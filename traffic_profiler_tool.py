"""
Advanced Network Traffic Profiler with Forensic Case Management
Master's Level Project: TOR Traffic Profiling with ML
Complete Integrated System with Session Logging, SOC Workflow, and Enhanced Visualizations
Author: Kaushal's Project Team
"""

import streamlit as st
import pandas as pd
import numpy as np
from scapy.all import *
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import json
import base64
import os
import pickle
import gzip
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from sklearn.preprocessing import StandardScaler

# ============== PAGE CONFIG & STYLING ==============
st.set_page_config(
    page_title="TOR Traffic Profiler - Forensic Analysis",
    layout="wide",
    page_icon="🔒",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main color scheme */
    :root {
        --primary: #1f77b4;
        --success: #2ca02c;
        --danger: #d62728;
        --warning: #ff7f0e;
    }
    
    /* Cards and sections */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Header styling */
    h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    
    h2 {
        border-bottom: 3px solid #667eea;
        padding-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ============== CONFIG ==============
#st.set_option('deprecation.showPyplotGlobalUse', False)

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "random_forest_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CLEAN_DATA_PATH = "clean_SelectedFeatures-10s-TOR-NonTOR.csv"
LABEL_COL = "label"
SESSIONS_DIR = "case_sessions"

# Create sessions directory if not exists
Path(SESSIONS_DIR).mkdir(exist_ok=True)

TRAINING_FEATURES = [
    ' Source Port', ' Destination Port', ' Protocol', ' Flow Duration',
    ' Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean', ' Flow IAT Std',
    ' Flow IAT Max', ' Flow IAT Min', 'Fwd IAT Mean', ' Fwd IAT Std',
    ' Fwd IAT Max', ' Fwd IAT Min', 'Bwd IAT Mean', ' Bwd IAT Std',
    ' Bwd IAT Max', ' Bwd IAT Min', 'Active Mean', ' Active Max',
    ' Active Min', 'Idle Mean', ' Idle Max', ' Idle Min'
]

# ============== LOAD MODEL & SCALER ==============
@st.cache_resource
def load_model_and_scaler():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_model_and_scaler()

# ============== SESSION MANAGEMENT ==============
class SessionManager:
    """Manage case session logging and replay"""
    
    @staticmethod
    def save_session(case_name, traffic_data, flow_data, metadata):
        """Save a case session to disk"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_id = f"{case_name}_{timestamp}"
        session_dir = os.path.join(SESSIONS_DIR, session_id)
        os.makedirs(session_dir, exist_ok=True)
        
        # Save packet data
        traffic_data.to_csv(os.path.join(session_dir, "packets.csv"), index=False)
        
        # Save flow data
        flow_data.to_csv(os.path.join(session_dir, "flows.csv"), index=False)
        
        # Save metadata
        metadata['session_id'] = session_id
        metadata['created_at'] = datetime.now().isoformat()
        with open(os.path.join(session_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=4, default=str)
        
        return session_id, session_dir
    
    @staticmethod
    def load_session(session_id):
        """Load a saved case session"""
        session_dir = os.path.join(SESSIONS_DIR, session_id)
        
        if not os.path.exists(session_dir):
            return None, None, None
        
        traffic_data = pd.read_csv(os.path.join(session_dir, "packets.csv"))
        flow_data = pd.read_csv(os.path.join(session_dir, "flows.csv"))
        
        with open(os.path.join(session_dir, "metadata.json"), 'r') as f:
            metadata = json.load(f)
        
        return traffic_data, flow_data, metadata
    
    @staticmethod
    def list_sessions():
        """List all saved sessions"""
        sessions = []
        if os.path.exists(SESSIONS_DIR):
            for session_id in os.listdir(SESSIONS_DIR):
                metadata_path = os.path.join(SESSIONS_DIR, session_id, "metadata.json")
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    sessions.append({
                        'id': session_id,
                        'name': metadata.get('case_name', 'Unknown'),
                        'created': metadata.get('created_at', 'Unknown'),
                        'packets': metadata.get('packet_count', 0),
                        'flows': metadata.get('flow_count', 0)
                    })
        return sessions

# ============== ANOMALY DETECTOR ==============
class AnomalyDetector:
    def __init__(self):
        self.baseline = {}
        self.threshold_multiplier = 3
    
    def establish_baseline(self, traffic_data):
        if not traffic_data.empty:
            self.baseline = {
                'mean_packet_size': traffic_data['Length'].mean(),
                'std_packet_size': traffic_data['Length'].std(),
                'mean_rate': len(traffic_data) / max(1, traffic_data['Time'].max() - traffic_data['Time'].min()),
                'common_ports': traffic_data['Dst_Port'].mode().tolist() if 'Dst_Port' in traffic_data else []
            }
    
    def detect_anomalies(self, traffic_data):
        anomalies = []
        if not self.baseline or traffic_data.empty:
            return anomalies
        
        for idx, row in traffic_data.iterrows():
            if abs(row['Length'] - self.baseline['mean_packet_size']) > self.threshold_multiplier * self.baseline['std_packet_size']:
                anomalies.append({
                    'index': idx,
                    'type': 'Unusual packet size',
                    'severity': 'Medium',
                    'value': row['Length']
                })
        
        return anomalies

# ============== TOR DETECTOR ==============
class TorDetector:
    def __init__(self):
        self.tor_ports = [9001, 9030, 9040, 9050, 9051, 443]
        self.tor_ips = set()
    
    def detect_tor_traffic(self, src_ip, dst_ip, dst_port, packet_size, timing_pattern):
        score = 0
        indicators = []
        
        if dst_port in self.tor_ports:
            score += 30
            indicators.append(f"TOR port: {dst_port}")
        
        if packet_size in range(500, 524):
            score += 25
            indicators.append("512-byte TOR cell")
        
        if timing_pattern and len(timing_pattern) > 3:
            variance = np.var(timing_pattern)
            if variance < 0.01:
                score += 20
                indicators.append("Regular timing")
        
        is_tor = score >= 50
        return {
            'is_tor': is_tor,
            'confidence': min(score, 100),
            'indicators': indicators
        }

# ============== DEVICE DISCOVERY ==============
class DeviceDiscovery:
    def __init__(self):
        self.devices = {}
    
    def discover_devices(self, traffic_data):
        device_stats = defaultdict(
            lambda: {
                'packets': 0,
                'bytes': 0,
                'protocols': set(),
                'first_seen': None,
                'last_seen': None
            }
        )
        
        for idx, row in traffic_data.iterrows():
            if 'Src_IP' in row and row['Src_IP'] != 'N/A':
                ip = row['Src_IP']
                device_stats[ip]['packets'] += 1
                device_stats[ip]['bytes'] += row.get('Length', 0)
                device_stats[ip]['protocols'].add(row.get('Protocol', 'Unknown'))
                
                time_val = row.get('Time', datetime.now())
                if device_stats[ip]['first_seen'] is None:
                    device_stats[ip]['first_seen'] = time_val
                device_stats[ip]['last_seen'] = time_val
        
        devices_list = []
        now_ts = datetime.now().timestamp()
        for ip, stats in device_stats.items():
            last_ts = (
                stats['last_seen'].timestamp()
                if isinstance(stats['last_seen'], datetime)
                else stats['last_seen']
            )
            devices_list.append({
                'IP': ip,
                'Packets': stats['packets'],
                'Bytes': stats['bytes'],
                'Protocols': ', '.join([str(p) for p in stats['protocols'] if pd.notna(p)]),
                'First_Seen': stats['first_seen'],
                'Last_Seen': stats['last_seen'],
                'Status': 'Active' if (now_ts - last_ts) < 300 else 'Inactive'
            })
        
        return pd.DataFrame(devices_list)

# ============== ENTROPY ANALYSIS ==============
def calculate_entropy(data):
    if not data:
        return 0
    entropy = 0
    for x in range(256):
        p_x = float(data.count(bytes([x]))) / len(data)
        if p_x > 0:
            entropy += -p_x * np.log2(p_x)
    return entropy

def analyze_payload_entropy(packet):
    try:
        if Raw in packet:
            payload = bytes(packet[Raw].load)
            entropy = calculate_entropy(payload)
            if entropy > 7.5:
                classification = "Encrypted/Compressed"
            elif entropy > 5.0:
                classification = "Mixed/Binary"
            else:
                classification = "Plain Text"
            return {'entropy': entropy, 'classification': classification}
    except:
        pass
    return {'entropy': 0, 'classification': 'No Payload'}

# ============== HELPER FUNCTIONS ==============
def map_protocol(protocol_num):
    protocol_map = {
        1: 'ICMP', 6: 'TCP', 17: 'UDP', 41: 'IPv6',
        47: 'GRE', 50: 'ESP', 51: 'AH'
    }
    return protocol_map.get(protocol_num, f'Unknown({protocol_num})')

def identify_service(port):
    services = {
        20: 'FTP-Data', 21: 'FTP', 22: 'SSH', 23: 'Telnet', 25: 'SMTP',
        53: 'DNS', 80: 'HTTP', 110: 'POP3', 143: 'IMAP', 443: 'HTTPS',
        3306: 'MySQL', 3389: 'RDP', 5432: 'PostgreSQL', 8080: 'HTTP-Alt',
        9001: 'TOR', 9050: 'TOR-SOCKS'
    }
    return services.get(port, f'Port-{port}')

# ============== PACKET ANALYZER ==============
class PacketAnalyzer:
    def __init__(self):
        self.packets = []
        self.tor_detector = TorDetector()
    
    def capture_packets(self, interface, count, timeout=30):
        try:
            self.packets = sniff(iface=interface, count=count, timeout=timeout)
            return True
        except Exception as e:
            st.error(f"Capture error: {e}")
            return False
    
    def analyze_packets(self):
        data = []
        timing_patterns = defaultdict(list)
        
        for pkt in self.packets:
            pkt_info = {
                'Time': float(pkt.time),
                'Src_IP': 'N/A',
                'Dst_IP': 'N/A',
                'Protocol': 'N/A',
                'Src_Port': 0,
                'Dst_Port': 0,
                'Length': len(pkt),
                'Flags': '',
                'Entropy': 0,
                'Entropy_Class': 'N/A'
            }
            
            if IP in pkt:
                pkt_info['Src_IP'] = pkt[IP].src
                pkt_info['Dst_IP'] = pkt[IP].dst
                pkt_info['Protocol'] = map_protocol(pkt[IP].proto)
            
            if TCP in pkt:
                pkt_info['Src_Port'] = pkt[TCP].sport
                pkt_info['Dst_Port'] = pkt[TCP].dport
                pkt_info['Flags'] = str(pkt[TCP].flags)
                pkt_info['Service'] = identify_service(pkt[TCP].dport)
                timing_patterns[pkt_info['Src_IP']].append(pkt_info['Time'])
            
            elif UDP in pkt:
                pkt_info['Src_Port'] = pkt[UDP].sport
                pkt_info['Dst_Port'] = pkt[UDP].dport
                pkt_info['Service'] = identify_service(pkt[UDP].dport)
            
            entropy_result = analyze_payload_entropy(pkt)
            pkt_info['Entropy'] = entropy_result['entropy']
            pkt_info['Entropy_Class'] = entropy_result['classification']
            
            if pkt_info['Dst_Port'] and pkt_info['Src_IP'] != 'N/A':
                pattern = (
                    timing_patterns[pkt_info['Src_IP']][-5:]
                    if len(timing_patterns[pkt_info['Src_IP']]) > 1
                    else []
                )
                tor_result = self.tor_detector.detect_tor_traffic(
                    pkt_info['Src_IP'],
                    pkt_info['Dst_IP'],
                    pkt_info['Dst_Port'],
                    pkt_info['Length'],
                    pattern
                )
                pkt_info['TOR_Suspected'] = tor_result['is_tor']
                pkt_info['TOR_Confidence'] = tor_result['confidence']
            
            data.append(pkt_info)
        
        return pd.DataFrame(data)

# ============== FLOW BUILDER ==============
class FlowBuilder:
    @staticmethod
    def build_flows_from_packets(packet_df):
        if packet_df.empty:
            return pd.DataFrame()
        
        flows = defaultdict(lambda: {
            'packets': [],
            'bytes': 0,
            'first_time': None,
            'last_time': None,
            'src_ip': '',
            'dst_ip': '',
            'src_port': 0,
            'dst_port': 0,
            'protocol': ''
        })
        
        for idx, row in packet_df.iterrows():
            flow_key = (
                row['Src_IP'],
                row['Dst_IP'],
                row['Src_Port'],
                row['Dst_Port'],
                row['Protocol']
            )
            
            flow = flows[flow_key]
            flow['packets'].append(row)
            flow['bytes'] += row['Length']
            flow['src_ip'] = row['Src_IP']
            flow['dst_ip'] = row['Dst_IP']
            flow['src_port'] = row['Src_Port']
            flow['dst_port'] = row['Dst_Port']
            flow['protocol'] = row['Protocol']
            
            if flow['first_time'] is None:
                flow['first_time'] = row['Time']
            flow['last_time'] = row['Time']
        
        flow_records = []
        for (src_ip, dst_ip, src_port, dst_port, protocol), flow in flows.items():
            duration = max(0.001, flow['last_time'] - flow['first_time'])
            packet_count = len(flow['packets'])
            
            flow_record = {
                'Src_IP': src_ip,
                'Dst_IP': dst_ip,
                'Src_Port': src_port,
                'Dst_Port': dst_port,
                'Protocol': protocol,
                'Flow_Duration': duration,
                'Flow_Bytes': flow['bytes'],
                'Flow_Packets': packet_count,
                'Flow_Bytes_Per_Sec': flow['bytes'] / duration if duration > 0 else 0,
                'Flow_Packets_Per_Sec': packet_count / duration if duration > 0 else 0,
                'Avg_Packet_Size': flow['bytes'] / packet_count if packet_count > 0 else 0,
                'First_Time': flow['first_time'],
                'Last_Time': flow['last_time'],
                'Heuristic_TOR': any(p.get('TOR_Suspected', False) for p in flow['packets']),
                'Max_Entropy': max([p.get('Entropy', 0) for p in flow['packets']] or [0]),
                'Avg_Entropy': np.mean([p.get('Entropy', 0) for p in flow['packets']] or [0]),
                'Investigation_Status': 'Pending',
                'Risk_Level': 'Unknown'
            }
            
            flow_records.append(flow_record)
        
        return pd.DataFrame(flow_records)

# ============== ENHANCED VISUALIZATIONS ==============
def create_protocol_chart(df):
    """Enhanced protocol distribution"""
    if df.empty or 'Protocol' not in df:
        return None
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    protocol_counts = df['Protocol'].value_counts().head(10)
    colors = plt.cm.Set3(np.linspace(0, 1, len(protocol_counts)))
    protocol_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_title('🔍 Protocol Distribution (Top 10)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Protocol', fontsize=12)
    ax.set_ylabel('Packet Count', fontsize=12)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig

def create_timeline_chart(df):
    """Enhanced traffic timeline"""
    if df.empty or 'Time' not in df:
        return None
    fig, ax = plt.subplots(figsize=(14, 6), facecolor='white')
    df['Time_Readable'] = pd.to_datetime(df['Time'], unit='s')
    df_sorted = df.sort_values('Time')
    
    # Color by TOR suspicion
    colors = ['#d62728' if x else '#2ca02c' for x in df_sorted.get('TOR_Suspected', [False]*len(df_sorted))]
    ax.scatter(df_sorted['Time_Readable'], df_sorted['Length'], c=colors, alpha=0.6, s=30)
    
    ax.set_title('📊 Traffic Timeline (Red=Suspected TOR, Green=Normal)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Packet Size (bytes)', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig

def create_entropy_chart(df):
    """Enhanced entropy distribution"""
    if df.empty or 'Entropy' not in df:
        return None
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    entropy_data = df[df['Entropy'] > 0]['Entropy']
    ax.hist(entropy_data, bins=50, color='#1f77b4', edgecolor='black', linewidth=1.2, alpha=0.7)
    ax.axvline(x=7.5, color='#d62728', linestyle='--', linewidth=2, label='Encryption Threshold')
    ax.axvline(x=entropy_data.mean(), color='#ff7f0e', linestyle='--', linewidth=2, label='Mean Entropy')
    ax.set_title('🔐 Payload Entropy Distribution', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Entropy Value', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig

def create_tor_pie_chart(df):
    """TOR vs Non-TOR pie chart"""
    if df.empty or 'TOR_Suspected' not in df:
        return None
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    tor_counts = df['TOR_Suspected'].value_counts()
    colors = ['#2ca02c', '#d62728']
    labels = ['Normal Traffic', 'Suspected TOR']
    ax.pie(
        tor_counts.values,
        labels=labels,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    ax.set_title('🎯 TOR vs Normal Traffic Distribution', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig

def create_flow_chart(flow_df):
    """Flow statistics"""
    if flow_df.empty or 'Flow_Duration' not in flow_df:
        return None
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    flow_data = flow_df[flow_df['Flow_Duration'] > 0]['Flow_Duration']
    ax.hist(flow_data, bins=40, color='#2ca02c', edgecolor='black', linewidth=1.2, alpha=0.7)
    ax.set_title('⏱️ Flow Duration Distribution', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Duration (seconds)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig

def create_ml_flow_pie(flow_df):
    """ML flow classification pie"""
    if flow_df.empty or 'ML_TOR_Label_Text' not in flow_df:
        return None
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='white')
    ml_counts = flow_df['ML_TOR_Label_Text'].value_counts()
    colors = ['#2ca02c', '#d62728']
    ax.pie(
        ml_counts.values,
        labels=ml_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    ax.set_title('🧠 ML-Based Flow Classification', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig

def create_device_chart(device_df):
    """Top devices by packet count"""
    if device_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    top_devices = device_df.nlargest(10, 'Packets')
    colors = ['#d62728' if 'Active' in status else '#2ca02c' for status in top_devices['Status']]
    ax.barh(top_devices['IP'], top_devices['Packets'], color=colors, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Packet Count', fontsize=12)
    ax.set_title('💻 Top 10 Most Active Devices', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    plt.tight_layout()
    return fig

# ============== EXPORT FUNCTIONS ==============
def export_to_csv(df, filename_prefix="report"):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{filename_prefix}_{timestamp}.csv"
    df.to_csv(filename, index=False)
    return filename

def export_to_json(data, filename_prefix="report"):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{filename_prefix}_{timestamp}.json"
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4, default=str)
    return filename

def get_download_link(df, filename="report.csv"):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">⬇️ Download {filename}</a>'

def generate_forensic_report(case_name, traffic_data, flow_data, metadata):
    """Generate comprehensive forensic report"""
    report = f"""
    ╔═══════════════════════════════════════════════════════════════╗
    ║          FORENSIC ANALYSIS REPORT - TOR PROFILER              ║
    ╚═══════════════════════════════════════════════════════════════╝
    
    CASE INFORMATION
    ├─ Case Name: {case_name}
    ├─ Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    ├─ Analysis Type: Network Traffic Profiling
    └─ Status: Active Investigation
    
    CAPTURE SUMMARY
    ├─ Total Packets Captured: {len(traffic_data)}
    ├─ Total Flows Identified: {len(flow_data)}
    ├─ Unique Source IPs: {traffic_data['Src_IP'].nunique() if 'Src_IP' in traffic_data else 'N/A'}
    ├─ Unique Destination IPs: {traffic_data['Dst_IP'].nunique() if 'Dst_IP' in traffic_data else 'N/A'}
    └─ Capture Duration: {metadata.get('duration', 'Unknown')} seconds
    
    TOR DETECTION RESULTS
    ├─ Heuristic-Based TOR Packets: {int(traffic_data['TOR_Suspected'].sum()) if 'TOR_Suspected' in traffic_data else 0}
    ├─ Heuristic TOR Percentage: {(traffic_data['TOR_Suspected'].sum() / len(traffic_data) * 100 if 'TOR_Suspected' in traffic_data and len(traffic_data) > 0 else 0):.2f}%
    ├─ ML-Based TOR Flows: {int(flow_data['ML_TOR_Label'].sum()) if 'ML_TOR_Label' in flow_data else 0}
    └─ ML TOR Percentage: {(flow_data['ML_TOR_Label'].sum() / len(flow_data) * 100 if 'ML_TOR_Label' in flow_data and len(flow_data) > 0 else 0):.2f}%
    
    NETWORK STATISTICS
    ├─ Average Packet Size: {traffic_data['Length'].mean() if 'Length' in traffic_data else 'N/A':.2f} bytes
    ├─ Average Payload Entropy: {traffic_data[traffic_data['Entropy'] > 0]['Entropy'].mean() if 'Entropy' in traffic_data else 0:.3f}
    ├─ Encrypted/Compressed Traffic: {len(traffic_data[traffic_data['Entropy_Class'] == 'Encrypted/Compressed']) if 'Entropy_Class' in traffic_data else 0} packets
    └─ Plain Text Traffic: {len(traffic_data[traffic_data['Entropy_Class'] == 'Plain Text']) if 'Entropy_Class' in traffic_data else 0} packets
    
    PROTOCOL BREAKDOWN
    """
    
    if 'Protocol' in traffic_data:
        for proto, count in traffic_data['Protocol'].value_counts().head(5).items():
            report += f"\n    ├─ {proto}: {count} packets"
    
    report += f"""
    
    ANOMALIES DETECTED
    ├─ Packet Size Anomalies: {metadata.get('anomaly_count', 0)}
    ├─ Device Anomalies: {metadata.get('device_anomalies', 0)}
    └─ Connection Pattern Anomalies: {metadata.get('connection_anomalies', 0)}
    
    RECOMMENDED ACTIONS
    ├─ [ ] Review flagged TOR flows
    ├─ [ ] Investigate anomalous devices
    ├─ [ ] Correlate with other security logs
    ├─ [ ] Document findings
    └─ [ ] Escalate if necessary
    
    ╔═══════════════════════════════════════════════════════════════╗
    ║                    END OF REPORT                              ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    return report

# ============== OFFLINE ML PAGE ==============
def run_offline_ml_page():
    st.subheader("🧠 Offline TOR Profiling with Trained ML Model")
    
    if model is None or scaler is None:
        st.error("❌ Trained model or scaler not found in 'models/' directory.")
        return
    
    st.markdown(
        "Load the cleaned TOR/Non-TOR dataset and get ML predictions and metrics."
    )
    
    uploaded_file = st.file_uploader(
        "Upload cleaned flow CSV",
        type=["csv"]
    )
    
    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    else:
        if st.button("📂 Load default dataset"):
            if os.path.exists(CLEAN_DATA_PATH):
                df = pd.read_csv(CLEAN_DATA_PATH)
                st.success(f"✅ Loaded {CLEAN_DATA_PATH}")
            else:
                st.error(f"❌ {CLEAN_DATA_PATH} not found.")
    
    if df is None:
        st.info("Please upload or load a dataset.")
        return
    
    if LABEL_COL not in df.columns:
        st.error(f"❌ Label column '{LABEL_COL}' not found.")
        return
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write("**Dataset Preview:**")
        st.dataframe(df.head(10), use_container_width=True, height=300)
    with col2:
        st.metric("Total Flows", len(df))
        st.metric("TOR Flows", int((df[LABEL_COL] == 1).sum()))
        st.metric("Non-TOR Flows", int((df[LABEL_COL] == 0).sum()))
    
    X = df.drop(columns=[LABEL_COL])
    y = df[LABEL_COL]
    
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    
    X_scaled = scaler.transform(X)
    proba = model.predict_proba(X_scaled)
    y_pred = model.predict(X_scaled)
    
    df_result = df.copy()
    df_result["ML_TOR_Prob"] = proba[:, 1]
    df_result["ML_Pred_Label"] = y_pred
    
    # Metrics
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    
    st.markdown("### 📊 ML Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🎯 Accuracy", f"{acc:.4f}")
    col2.metric("✅ Precision", f"{prec:.4f}")
    col3.metric("📍 Recall", f"{rec:.4f}")
    col4.metric("⚖️ F1-Score", f"{f1:.4f}")
    
    cm_df = pd.DataFrame(
        cm,
        index=["True Non-Tor", "True Tor"],
        columns=["Pred Non-Tor", "Pred Tor"]
    )
    st.write("**Confusion Matrix:**")
    st.dataframe(cm_df)
    
    # Feature importance
    feature_importance = model.feature_importances_
    top_idx = np.argsort(feature_importance)[::-1][:10]
    top_features = X.columns[top_idx].tolist()
    top_scores = feature_importance[top_idx].tolist()
    
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')
    colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
    ax.barh(top_features, top_scores, color=colors, edgecolor='black', linewidth=1.2)
    ax.set_xlabel('Importance Score', fontsize=12)
    ax.set_title('🔍 Top 10 Feature Importance', fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    plt.tight_layout()
    st.pyplot(fig)
    
    st.write("**ML Predictions on Full Dataset:**")
    st.dataframe(df_result.head(50), use_container_width=True, height=300)
    
    if st.button("💾 Export ML Results"):
        filename = export_to_csv(df_result, "ml_predictions")
        st.success(f"✅ Exported: {filename}")

# ============== REAL-TIME ML FLOW PAGE ==============
def run_live_ml_flow_page():
    st.subheader("⚡ Real-Time ML Flow Classification")
    
    if model is None or scaler is None:
        st.error("❌ Trained model not found.")
        return
    
    if not st.session_state.captured or st.session_state.traffic_data.empty:
        st.warning("⚠️ Please capture packets first.")
        return
    
    packet_df = st.session_state.traffic_data
    flow_df = FlowBuilder.build_flows_from_packets(packet_df)
    
    if flow_df.empty:
        st.warning("No flows built.")
        return
    
    st.success(f"✅ Built {len(flow_df)} flows from {len(packet_df)} packets")
    
    # ML feature preparation
    X_live = pd.DataFrame(0.0, index=range(len(flow_df)), columns=TRAINING_FEATURES)
    
    feature_mapping = {
        ' Source Port': 'Src_Port',
        ' Destination Port': 'Dst_Port',
        ' Protocol': 'Protocol',
        ' Flow Duration': 'Flow_Duration',
        ' Flow Bytes/s': 'Flow_Bytes_Per_Sec',
        ' Flow Packets/s': 'Flow_Packets_Per_Sec',
    }
    
    for train_col, live_col in feature_mapping.items():
        if live_col in flow_df.columns:
            if live_col == 'Protocol':
                protocol_map = {'TCP': 6, 'UDP': 17, 'ICMP': 1}
                X_live[train_col] = flow_df[live_col].map(
                    lambda x: protocol_map.get(str(x), 0)
                )
            else:
                X_live[train_col] = flow_df[live_col].fillna(0)
    
    X_live[' Flow IAT Mean'] = flow_df['Avg_Entropy'].fillna(0)
    X_live[' Flow IAT Std'] = flow_df['Max_Entropy'].fillna(0)
    
    X_live = X_live.replace([np.inf, -np.inf], np.nan)
    X_live = X_live.fillna(0)
    
    X_live_scaled = scaler.transform(X_live)
    proba = model.predict_proba(X_live_scaled)
    y_pred = model.predict(X_live_scaled)
    
    flow_df['ML_TOR_Prob'] = proba[:, 1]
    flow_df['ML_TOR_Label'] = y_pred
    flow_df['ML_TOR_Label_Text'] = flow_df['ML_TOR_Label'].map({0: 'Non-TOR', 1: 'TOR'})
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flows", len(flow_df))
    col2.metric("ML-Predicted TOR", int(flow_df['ML_TOR_Label'].sum()))
    col3.metric("Heuristic TOR", int(flow_df['Heuristic_TOR'].sum()))
    
    agreement = (
        (flow_df['Heuristic_TOR'] == (flow_df['ML_TOR_Label'] == 1)).sum()
        / len(flow_df)
    ) * 100 if len(flow_df) > 0 else 0
    col4.metric("Heuristic-ML Agreement %", f"{agreement:.1f}%")
    
    # Visualizations
    col1, col2 = st.columns(2)
    with col1:
        fig1 = create_ml_flow_pie(flow_df)
        if fig1:
            st.pyplot(fig1)
    with col2:
        fig2 = create_flow_chart(flow_df)
        if fig2:
            st.pyplot(fig2)
    
    st.write("**ML-Classified Flows:**")
    display_cols = [
        'Src_IP', 'Dst_IP', 'Src_Port', 'Dst_Port',
        'Flow_Duration', 'Flow_Bytes_Per_Sec', 'Flow_Packets',
        'ML_TOR_Label_Text', 'ML_TOR_Prob', 'Investigation_Status'
    ]
    
    # Allow tagging
    st.markdown("### 🏷️ Investigation Workflow")
    
    # Create editable dataframe for tagging
    flow_display = flow_df[display_cols].copy()
    flow_display['Investigation_Status'] = flow_display['Investigation_Status'].fillna('Pending')
    
    st.write("**Tag suspicious flows for investigation:**")
    st.dataframe(flow_display, use_container_width=True, height=400)
    
    # TOR flows
    tor_flows = flow_df[flow_df['ML_TOR_Label'] == 1]
    if not tor_flows.empty:
        st.markdown("### 🎯 Suspected TOR Flows")
        st.warning(f"⚠️ Found {len(tor_flows)} flows flagged as TOR by ML model")
        st.dataframe(tor_flows[display_cols], use_container_width=True)
    
    if st.button("💾 Export Flow Analysis"):
        filename = export_to_csv(flow_df, "live_flow_analysis")
        st.success(f"✅ Exported: {filename}")

# ============== CASE MANAGEMENT PAGE ==============
def run_case_management_page():
    st.subheader("📋 Case Session Management")
    
    st.markdown("### 💾 Save Current Session")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        case_name = st.text_input("Case Name (e.g., 'Suspect-A-2025-01-15')")
    with col2:
        if st.button("Save Session", type="primary"):
            if not case_name:
                st.error("Please enter a case name")
            elif not st.session_state.captured:
                st.error("No capture data to save")
            else:
                metadata = {
                    'case_name': case_name,
                    'packet_count': len(st.session_state.traffic_data),
                    'flow_count': len(st.session_state.get('flow_data', pd.DataFrame())),
                    'duration': 'Unknown'
                }
                session_id, session_dir = SessionManager.save_session(
                    case_name,
                    st.session_state.traffic_data,
                    st.session_state.get('flow_data', pd.DataFrame()),
                    metadata
                )
                st.success(f"✅ Saved session: {session_id}")
    
    st.markdown("---")
    st.markdown("### 📂 Load Previous Sessions")
    
    sessions = SessionManager.list_sessions()
    if sessions:
        session_df = pd.DataFrame(sessions)
        st.dataframe(session_df, use_container_width=True)
        
        selected_session = st.selectbox(
            "Select session to load:",
            [s['id'] for s in sessions]
        )
        
        if st.button("🔄 Load Selected Session"):
            traffic_data, flow_data, metadata = SessionManager.load_session(selected_session)
            if traffic_data is not None:
                st.session_state.traffic_data = traffic_data
                st.session_state.flow_data = flow_data
                st.session_state.captured = True
                st.success(f"✅ Loaded: {metadata['case_name']}")
                st.rerun()
    else:
        st.info("No saved sessions yet.")

# ============== MAIN APPLICATION ==============
def main():
    st.title("🔒 Advanced Network Traffic Profiler")
    st.markdown("### Master's Project: TOR Traffic Profiling with ML & Forensic Analysis")
    st.markdown("Integrated system for live packet capture, ML-based TOR detection, and case management")
    st.markdown("---")
    
    # Initialize session state
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = PacketAnalyzer()
        st.session_state.device_discovery = DeviceDiscovery()
        st.session_state.anomaly_detector = AnomalyDetector()
        st.session_state.traffic_data = pd.DataFrame()
        st.session_state.flow_data = pd.DataFrame()
        st.session_state.captured = False
    
    # Sidebar
    st.sidebar.header("⚙️ CAPTURE CONFIGURATION")
    interface = st.sidebar.text_input(
        "Network Interface",
        value="eth0",
        help="e.g., eth0, wlan0"
    )
    packet_count = st.sidebar.slider(
        "Packets to Capture",
        min_value=10,
        max_value=2000,
        value=200,
        step=50
    )
    timeout = st.sidebar.slider(
        "Timeout (seconds)",
        min_value=10,
        max_value=180,
        value=30,
        step=10
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("📊 ANALYSIS OPTIONS")
    show_anomalies = st.sidebar.checkbox("Anomaly Detection", value=True)
    show_tor_detection = st.sidebar.checkbox("TOR Detection", value=True)
    show_entropy = st.sidebar.checkbox("Entropy Analysis", value=True)
    show_devices = st.sidebar.checkbox("Device Discovery", value=True)
    
    st.sidebar.markdown("---")
    
    # Capture button
    if st.sidebar.button("🚀 START PACKET CAPTURE", type="primary", use_container_width=True):
        with st.spinner(f"Capturing {packet_count} packets from {interface}..."):
            success = st.session_state.analyzer.capture_packets(
                interface,
                packet_count,
                timeout
            )
            if success:
                st.session_state.traffic_data = st.session_state.analyzer.analyze_packets()
                st.session_state.flow_data = FlowBuilder.build_flows_from_packets(
                    st.session_state.traffic_data
                )
                st.session_state.captured = True
                st.sidebar.success(f"✅ Captured {len(st.session_state.traffic_data)} packets!")
    
    # Main tabs
    main_tabs = st.tabs([
        "📡 Live Packet Analysis",
        "⚡ Real-Time ML Flow Classification",
        "🧠 Offline ML on Dataset",
        "📋 Case Management"
    ])
    
    # -------- TAB 1: LIVE PACKET ANALYSIS ----------
    with main_tabs[0]:
        if st.session_state.captured and not st.session_state.traffic_data.empty:
            df = st.session_state.traffic_data
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📦 Total Packets", len(df))
            with col2:
                st.metric("🔗 Unique IPs", df['Src_IP'].nunique())
            with col3:
                tor_count = df['TOR_Suspected'].sum() if 'TOR_Suspected' in df else 0
                st.metric("🎯 Heuristic TOR", int(tor_count))
            with col4:
                avg_entropy = (
                    df[df['Entropy'] > 0]['Entropy'].mean()
                    if 'Entropy' in df else 0
                )
                st.metric("🔐 Avg Entropy", f"{avg_entropy:.2f}")
            
            st.markdown("---")
            
            sub_tabs = st.tabs([
                "📋 Packet Data",
                "📊 Visualizations",
                "🎯 TOR Detection",
                "💻 Devices",
                "⚠️ Anomalies",
                "📁 Export"
            ])
            
            with sub_tabs[0]:
                st.subheader("Captured Packet Data")
                st.dataframe(df, use_container_width=True, height=400)
            
            with sub_tabs[1]:
                st.subheader("Traffic Visualizations")
                c1, c2 = st.columns(2)
                with c1:
                    fig1 = create_protocol_chart(df)
                    if fig1:
                        st.pyplot(fig1)
                with c2:
                    fig_pie = create_tor_pie_chart(df)
                    if fig_pie:
                        st.pyplot(fig_pie)
                
                if show_entropy:
                    fig2 = create_entropy_chart(df)
                    if fig2:
                        st.pyplot(fig2)
                
                fig3 = create_timeline_chart(df)
                if fig3:
                    st.pyplot(fig3)
            
            with sub_tabs[2]:
                if show_tor_detection:
                    st.subheader("🎯 Heuristic TOR Detection")
                    tor_traffic = (
                        df[df['TOR_Suspected'] == True]
                        if 'TOR_Suspected' in df else pd.DataFrame()
                    )
                    if not tor_traffic.empty:
                        st.warning(
                            f"⚠️ Detected {len(tor_traffic)} suspected TOR packets"
                        )
                        st.dataframe(
                            tor_traffic[[
                                'Time', 'Src_IP', 'Dst_IP', 'Dst_Port',
                                'TOR_Confidence', 'Length', 'Entropy_Class'
                            ]],
                            use_container_width=True
                        )
                    else:
                        st.success("✅ No TOR packets detected")
            
            with sub_tabs[3]:
                if show_devices:
                    st.subheader("💻 Discovered Devices")
                    devices_df = st.session_state.device_discovery.discover_devices(df)
                    if not devices_df.empty:
                        c1, c2 = st.columns([1, 2])
                        with c1:
                            st.metric("Total Devices", len(devices_df))
                            active = len(devices_df[devices_df['Status'] == 'Active'])
                            st.metric("Active Now", active)
                        with c2:
                            fig_dev = create_device_chart(devices_df)
                            if fig_dev:
                                st.pyplot(fig_dev)
                        
                        st.dataframe(devices_df, use_container_width=True)
            
            with sub_tabs[4]:
                if show_anomalies:
                    st.subheader("⚠️ Anomaly Detection")
                    st.session_state.anomaly_detector.establish_baseline(df)
                    anomalies = st.session_state.anomaly_detector.detect_anomalies(df)
                    if anomalies:
                        st.warning(f"⚠️ {len(anomalies)} anomalies detected")
                        for anomaly in anomalies[:20]:
                            st.error(
                                f"Row {anomaly['index']}: {anomaly['type']} "
                                f"(Size: {anomaly['value']:.0f} bytes)"
                            )
                    else:
                        st.success("✅ No anomalies")
            
            with sub_tabs[5]:
                st.subheader("📁 Export Options")
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button("📊 Export Packets CSV"):
                        filename = export_to_csv(df, "packets")
                        st.success(f"✅ {filename}")
                with c2:
                    if st.button("📊 Export Flows CSV"):
                        flow_df = st.session_state.flow_data
                        if not flow_df.empty:
                            filename = export_to_csv(flow_df, "flows")
                            st.success(f"✅ {filename}")
                with c3:
                    if st.button("📄 Generate Report"):
                        report = generate_forensic_report(
                            "Quick Analysis",
                            df,
                            st.session_state.flow_data,
                            {'duration': 'N/A'}
                        )
                        st.text(report)
        
        else:
            st.info("👈 Configure and click 'START PACKET CAPTURE'")
            st.markdown("""
            ### 🎯 Live Packet Analysis Features:
            - ✅ Real-time packet capture
            - ✅ Heuristic TOR detection
            - ✅ Payload entropy analysis
            - ✅ Anomaly detection
            - ✅ Device discovery
            - ✅ Enhanced visualizations
            - ✅ Forensic reporting
            """)
    
    # -------- TAB 2: REAL-TIME ML FLOW ----------
    with main_tabs[1]:
        run_live_ml_flow_page()
    
    # -------- TAB 3: OFFLINE ML ----------
    with main_tabs[2]:
        run_offline_ml_page()
    
    # -------- TAB 4: CASE MANAGEMENT ----------
    with main_tabs[3]:
        run_case_management_page()

if __name__ == "__main__":
    main()
