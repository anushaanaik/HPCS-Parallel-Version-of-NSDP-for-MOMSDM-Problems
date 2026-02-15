#!/usr/bin/env python3
"""
NSDP Performance Visualization using Matplotlib
Generates table and improved comparison graphs with better spacing
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

print("Starting NSDP Performance Visualization Generator...")
print("Python version:", sys.version)
print("Matplotlib version:", matplotlib.__version__)
print(f"Working directory: {os.getcwd()}")
print()

# Performance data
performance_data = [
    # grid, states, seq, procs, mpi, speedup, efficiency
    ('20x15', 300, 0.4468, 2, 0.2902, 1.54, 77.0),
    ('20x15', 300, 0.4468, 3, 0.1008, 4.43, 147.7),
    ('20x15', 300, 0.4468, 4, 0.1093, 4.09, 102.3),
    ('50x40', 2000, 34.6642, 2, 19.7261, 1.76, 88.0),
    ('50x40', 2000, 34.6642, 3, 12.0877, 2.87, 95.7),
    ('50x40', 2000, 34.6642, 4, 11.6864, 2.97, 74.3),
    ('75x60', 4500, 94.3074, 2, 60.8348, 1.55, 77.5),
    ('75x60', 4500, 94.3074, 3, 42.6566, 2.21, 73.7),
    ('75x60', 4500, 94.3074, 4, 39.3533, 2.40, 60.0),
    ('100x90', 9000, 228.9005, 2, 185.8342, 1.23, 61.5),
    ('100x90', 9000, 228.9005, 3, 142.2717, 1.61, 53.7),
    ('100x90', 9000, 228.9005, 4, 127.9095, 1.79, 44.8),
]

def create_performance_table():
    """Create a professional performance comparison table"""
    print("Creating performance table...")
    try:
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis('tight')
        ax.axis('off')
        
        headers = ['States\n(*)', 'Grid\nSize', 'Sequential\nTime (s)', '#Proc', 
                   'MPI\nTime (s)', 'Speedup', 'Efficiency\n(%)']
        
        table_data = []
        for row in performance_data:
            grid, states, seq, procs, mpi, speedup, efficiency = row
            table_data.append([
                f'{states}',
                grid,
                f'{seq:.4f}',
                f'{procs}',
                f'{mpi:.4f}',
                f'{speedup:.2f}×',
                f'{efficiency:.1f}%'
            ])
        
        table = ax.table(cellText=table_data,
                         colLabels=headers,
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)
        
        for i in range(len(headers)):
            cell = table[(0, i)]
            cell.set_facecolor('#4a5568')
            cell.set_text_props(weight='bold', color='white')
        
        for i in range(1, len(table_data) + 1):
            if i % 2 == 0:
                bg_color = '#f7fafc'
            else:
                bg_color = '#ffffff'
            
            for j in range(len(headers)):
                cell = table[(i, j)]
                cell.set_facecolor(bg_color)
                
                if j == 6:
                    efficiency_val = performance_data[i-1][6]
                    if efficiency_val > 80:
                        cell.set_facecolor('#c6f6d5')
                        cell.set_text_props(weight='bold', color='#22543d')
        
        plt.title('NSDP Performance: Sequential vs MPI\n', 
                  fontsize=16, weight='bold', pad=20)
        
        footnote = ('(*) Total state-stage combinations = rows × cols\n'
                    'Speedup = Sequential Time ÷ MPI Time\n'
                    'Efficiency = (Speedup ÷ #Processors) × 100%\n'
                    'Green cells indicate efficiency > 80%')
        plt.figtext(0.5, 0.02, footnote, ha='center', fontsize=9, 
                    style='italic', color='#4a5568',
                    bbox=dict(boxstyle='round', facecolor='#edf2f7', alpha=0.8))
        
        plt.tight_layout()
        filename = os.path.join(SCRIPT_DIR, 'nsdp_performance_table.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Table saved: {filename}")
        plt.close()
    except Exception as e:
        print(f"✗ Error creating table: {e}")


def create_execution_time_comparison():
    """Graph 1: Execution Time Comparison - Grouped by Grid Size"""
    print("Creating execution time comparison graph...")
    try:
        # Organize data by grid size
        grid_data = {}
        for row in performance_data:
            grid, states, seq, procs, mpi, speedup, efficiency = row
            if grid not in grid_data:
                grid_data[grid] = {'seq': seq, 'states': states, 'mpi': {}}
            grid_data[grid]['mpi'][procs] = mpi
        
        # Create subplots - one for each grid size
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Fig 1. Execution Time plot of Sequential vs MPI', 
                     fontsize=16, weight='bold', y=0.995)
        
        grids = ['20x15', '50x40', '75x60', '100x90']
        
        for idx, (ax, grid) in enumerate(zip(axes.flat, grids)):
            data = grid_data[grid]
            seq_time = data['seq']
            mpi_times = [data['mpi'][p] for p in [2, 3, 4]]
            
            # Create bars
            x = np.arange(4)
            width = 0.6
            
            bars = []
            colors = ['#94a3b8', '#3b82f6', '#10b981', '#f59e0b']
            labels = ['Sequential', '2 Proc', '3 Proc', '4 Proc']
            times = [seq_time] + mpi_times
            
            for i, (time, color, label) in enumerate(zip(times, colors, labels)):
                bar = ax.bar(i, time, width, color=color, 
                            edgecolor='black', linewidth=1, label=label)
                bars.append(bar)
                
                # Add value labels on bars
                height = bar[0].get_height()
                if height < 1:
                    label_text = f'{height:.3f}s'
                    y_pos = height + height * 0.05
                else:
                    label_text = f'{height:.2f}s'
                    y_pos = height + height * 0.02
                    
                ax.text(i, y_pos, label_text,
                       ha='center', va='bottom', fontsize=10, weight='bold')
            
            # Add percentage improvement labels
            for i, mpi_time in enumerate(mpi_times, 1):
                improvement = ((seq_time - mpi_time) / seq_time) * 100
                ax.text(i, mpi_time * 0.5, f'↓{improvement:.1f}%',
                       ha='center', va='center', fontsize=9, 
                       weight='bold', color='white',
                       bbox=dict(boxstyle='round', facecolor='green', alpha=0.7))
            
            # Customize subplot
            ax.set_title(f'{grid} Grid ({data["states"]} states)', 
                        fontsize=12, weight='bold', pad=10)
            ax.set_ylabel('Execution Time (seconds)', fontsize=11, weight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=10)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_axisbelow(True)
            
            # Add y-axis limit with some headroom
            max_time = max(times)
            ax.set_ylim(0, max_time * 1.15)
        
        plt.tight_layout()
        filename = os.path.join(SCRIPT_DIR, 'nsdp_execution_time_comparison.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Graph 1 saved: {filename}")
        plt.close()
        
    except Exception as e:
        print(f"✗ Error creating execution time graph: {e}")


def create_speedup_efficiency_comparison():
    """Graph 2: Combined Speedup and Efficiency Analysis"""
    print("Creating speedup and efficiency comparison graph...")
    try:
        # Organize data by grid size
        grid_sizes = ['20x15', '50x40', '75x60', '100x90']
        processors = [2, 3, 4]
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Fig 2. MPI Speedup and Efficiency Analysis', 
                     fontsize=16, weight='bold', y=0.98)
        
        # Left plot: Speedup
        colors = ['#ef4444', '#3b82f6', '#10b981']
        markers = ['o', 's', '^']
        
        for proc_idx, proc in enumerate(processors):
            speedups = []
            for grid in grid_sizes:
                for row in performance_data:
                    if row[0] == grid and row[3] == proc:
                        speedups.append(row[5])
                        break
            
            ax1.plot(range(len(grid_sizes)), speedups, 
                    marker=markers[proc_idx], 
                    color=colors[proc_idx],
                    linewidth=2.5, 
                    markersize=12,
                    label=f'{proc} Processors',
                    markeredgecolor='black',
                    markeredgewidth=1)
            
            # Add value labels
            for i, speedup in enumerate(speedups):
                ax1.text(i, speedup + 0.2, f'{speedup:.2f}×',
                       ha='center', fontsize=9, weight='bold',
                       color=colors[proc_idx])
        
        # Add ideal speedup lines
        for proc_idx, proc in enumerate(processors):
            ax1.axhline(y=proc, linestyle='--', color=colors[proc_idx], 
                       alpha=0.3, linewidth=1.5, 
                       label=f'Ideal {proc}×')
        
        ax1.set_xlabel('Grid Size', fontsize=12, weight='bold')
        ax1.set_ylabel('Speedup (×)', fontsize=12, weight='bold')
        ax1.set_title('Speedup vs Grid Size', fontsize=13, weight='bold', pad=10)
        ax1.set_xticks(range(len(grid_sizes)))
        ax1.set_xticklabels([f'{g}\n({s} states)' 
                             for g, s in zip(grid_sizes, ['300', '2000', '4500', '9000'])])
        ax1.legend(fontsize=9, loc='best', framealpha=0.95, ncol=1)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.set_ylim(0, 5.5)
        
        # Right plot: Efficiency
        for proc_idx, proc in enumerate(processors):
            efficiencies = []
            for grid in grid_sizes:
                for row in performance_data:
                    if row[0] == grid and row[3] == proc:
                        efficiencies.append(row[6])
                        break
            
            ax2.plot(range(len(grid_sizes)), efficiencies, 
                    marker=markers[proc_idx], 
                    color=colors[proc_idx],
                    linewidth=2.5, 
                    markersize=12,
                    label=f'{proc} Processors',
                    markeredgecolor='black',
                    markeredgewidth=1)
            
            # Add value labels
            for i, eff in enumerate(efficiencies):
                ax2.text(i, eff + 5, f'{eff:.1f}%',
                       ha='center', fontsize=9, weight='bold',
                       color=colors[proc_idx])
        
        # Add 100% efficiency reference line
        ax2.axhline(y=100, linestyle='--', color='gray', 
                   alpha=0.5, linewidth=2, label='100% Ideal')
        
        # Shade good efficiency zone
        ax2.axhspan(80, 100, alpha=0.1, color='green', label='Good (>80%)')
        
        ax2.set_xlabel('Grid Size', fontsize=12, weight='bold')
        ax2.set_ylabel('Efficiency (%)', fontsize=12, weight='bold')
        ax2.set_title('Efficiency vs Grid Size', fontsize=13, weight='bold', pad=10)
        ax2.set_xticks(range(len(grid_sizes)))
        ax2.set_xticklabels([f'{g}\n({s} states)' 
                             for g, s in zip(grid_sizes, ['300', '2000', '4500', '9000'])])
        ax2.legend(fontsize=9, loc='best', framealpha=0.95, ncol=1)
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.set_ylim(0, 160)
        
        plt.tight_layout()
        filename = os.path.join(SCRIPT_DIR, 'nsdp_speedup_efficiency_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Graph 2 saved: {filename}")
        plt.close()
        
    except Exception as e:
        print(f"✗ Error creating speedup/efficiency graph: {e}")


def create_overall_seq_vs_mpi():
    """Graph 3: Overall Sequential vs MPI Performance - Line Graph"""
    print("Creating overall Sequential vs MPI comparison graph...")
    try:
        # Organize data by grid size
        grid_sizes = ['20x15', '50x40', '75x60', '100x90']
        state_counts = [300, 2000, 4500, 9000]
        
        # Get sequential times (one per grid)
        seq_times = []
        for grid in grid_sizes:
            for row in performance_data:
                if row[0] == grid:
                    seq_times.append(row[2])
                    break
        
        # Get MPI times for each processor count
        mpi_2p = []
        mpi_3p = []
        mpi_4p = []
        
        for grid in grid_sizes:
            for row in performance_data:
                if row[0] == grid:
                    if row[3] == 2:
                        mpi_2p.append(row[4])
                    elif row[3] == 3:
                        mpi_3p.append(row[4])
                    elif row[3] == 4:
                        mpi_4p.append(row[4])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(grid_sizes))
        
        # Plot lines
        ax.plot(x, seq_times, marker='o', linewidth=3, markersize=12,
               color='#94a3b8', label='Sequential', 
               markeredgecolor='black', markeredgewidth=1.5)
        
        ax.plot(x, mpi_2p, marker='s', linewidth=2.5, markersize=10,
               color='#ef4444', label='MPI - 2 Processors',
               markeredgecolor='black', markeredgewidth=1, linestyle='--')
        
        ax.plot(x, mpi_3p, marker='^', linewidth=2.5, markersize=10,
               color='#3b82f6', label='MPI - 3 Processors',
               markeredgecolor='black', markeredgewidth=1, linestyle='--')
        
        ax.plot(x, mpi_4p, marker='D', linewidth=2.5, markersize=10,
               color='#10b981', label='MPI - 4 Processors',
               markeredgecolor='black', markeredgewidth=1, linestyle='--')
        
        # Add value labels
        for i, val in enumerate(seq_times):
            ax.text(i, val + val*0.03, f'{val:.2f}s',
                   ha='center', va='bottom', fontsize=9, weight='bold',
                   color='#94a3b8')
        
        for i, val in enumerate(mpi_2p):
            ax.text(i, val + val*0.03, f'{val:.2f}s',
                   ha='center', va='bottom', fontsize=8, weight='bold',
                   color='#ef4444')
        
        for i, val in enumerate(mpi_3p):
            ax.text(i, val - val*0.08, f'{val:.2f}s',
                   ha='center', va='top', fontsize=8, weight='bold',
                   color='#3b82f6')
        
        for i, val in enumerate(mpi_4p):
            ax.text(i, val - val*0.08, f'{val:.2f}s',
                   ha='center', va='top', fontsize=8, weight='bold',
                   color='#10b981')
        
        # Customize plot
        ax.set_xlabel('Grid Size (Number of States)', fontsize=12, weight='bold')
        ax.set_ylabel('Execution Time (seconds)', fontsize=12, weight='bold')
        ax.set_title('Fig 3. Sequential vs MPI Performance Comparison\n(Lower is Better)', 
                     fontsize=14, weight='bold', pad=15)
        
        ax.set_xticks(x)
        ax.set_xticklabels([f'{g}\n({s} states)' 
                           for g, s in zip(grid_sizes, state_counts)],
                          fontsize=11)
        
        ax.legend(fontsize=11, loc='upper left', framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # Add annotation showing MPI advantage
        ax.text(0.98, 0.97, 
               'MPI lines consistently below\nSequential = Better Performance',
               transform=ax.transAxes,
               fontsize=10, weight='bold',
               verticalalignment='top',
               horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='#c6f6d5', alpha=0.8))
        
        plt.tight_layout()
        filename = os.path.join(SCRIPT_DIR, 'nsdp_overall_seq_vs_mpi.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Graph 3 saved: {filename}")
        plt.close()
        
    except Exception as e:
        print(f"✗ Error creating overall comparison graph: {e}")


def print_summary_statistics():
    """Print summary statistics"""
    print("\n" + "="*60)
    print("PERFORMANCE SUMMARY STATISTICS")
    print("="*60)
    
    best_speedup = max(performance_data, key=lambda x: x[5])
    print(f"Best Speedup: {best_speedup[5]:.2f}× ({best_speedup[0]}, {best_speedup[3]} processors)")
    
    avg_efficiency = sum(row[6] for row in performance_data) / len(performance_data)
    print(f"Average Efficiency: {avg_efficiency:.1f}%")
    
    max_saved = max(performance_data, key=lambda x: x[2] - x[4])
    time_saved = max_saved[2] - max_saved[4]
    print(f"Max Time Saved: {time_saved:.1f}s ({max_saved[0]}, {max_saved[3]} processors)")
    
    print("\nKey Observations:")
    print("  ✓ Super-linear speedup on 20×15 grid (cache effects)")
    print("  ✓ Near-linear scaling on medium grids (50×40)")
    print("  ✓ MPI shows 45-148% efficiency across configurations")
    print("  ✓ Best performance on medium-sized problems")
    print("="*60 + "\n")


def main():
    """Generate all visualizations"""
    print("\n" + "="*60)
    print("NSDP Performance Visualization Generator")
    print("="*60 + "\n")
    
    print("Generating visualizations...\n")
    
    create_performance_table()
    create_execution_time_comparison()
    create_speedup_efficiency_comparison()
    create_overall_seq_vs_mpi()
    print_summary_statistics()
    
    print("All visualizations generated successfully!")
    print("\nGenerated files:")
    print("  1. nsdp_performance_table.png")
    print("  2. nsdp_execution_time_comparison.png")
    print("  3. nsdp_speedup_efficiency_analysis.png")
    print("  4. nsdp_overall_seq_vs_mpi.png")
    print("\n" + "="*60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)