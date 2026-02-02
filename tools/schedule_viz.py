#!/usr/bin/env python3
"""Interactive schedule visualization using Textual."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from textual.app import App, ComposeResult
from textual.widgets import Static, Footer, Header
from textual.containers import Vertical, Horizontal
from textual.binding import Binding
from rich.text import Text
from rich.table import Table
from rich.panel import Panel
from collections import defaultdict

from problem import SLOT_LIMITS, SCRATCH_SIZE, VLEN

BATCH_COLORS = [
    "bright_cyan", "bright_magenta", "bright_yellow", "bright_green",
    "bright_red", "bright_blue", "cyan", "magenta", "yellow", "green",
]

# Symbols for sparkline
SPARK = " ▁▂▃▄▅▆▇█"


def load_schedule_data(num_batches: int = 6):
    """Load schedule data from the compiler."""
    from compiler.ssa import SSAConverter
    from compiler.scheduler import build_dep_graph, eliminate_dead_code
    from compiler.incremental_batch import IncrementalBatchScheduler
    from perf_takehome import KernelBuilder
    import perf_takehome

    kb = KernelBuilder()
    kb.scratch = {'inp_indices_p': 0, 'inp_values_p': 1, 'forest_values_p': 2, 'n_nodes': 3}
    kb.scratch_next = 100
    kb.ops = []

    original = perf_takehome.IRCompiler.compile
    perf_takehome.IRCompiler.compile = lambda ops: ops
    batch_size = num_batches * 8
    kb.build_kernel(forest_height=10, n_nodes=2047, rounds=16, batch_size=batch_size)
    ops = kb.instrs
    perf_takehome.IRCompiler.compile = original

    ir_nodes = SSAConverter().convert(ops)
    dep_nodes = build_dep_graph(ir_nodes)
    dep_nodes = eliminate_dead_code(dep_nodes)

    scheduler = IncrementalBatchScheduler(dep_nodes)
    bundles, const_encoding, expanded_to_alu = scheduler.schedule(debug=False, return_extra=True)

    cycle_data = defaultdict(list)
    node_info = {}  # node_id -> (scheduled_cycle, last_use_cycle, is_vector)
    
    # Track ALU ops from expansions per cycle
    alu_expansion_count = defaultdict(int)
    for nid, schedule in expanded_to_alu.items():
        for cycle, lane in schedule:
            alu_expansion_count[cycle] += 1
    
    for node in dep_nodes:
        if hasattr(node, 'scheduled_index') and node.scheduled_index is not None:
            cycle = node.scheduled_index
            batch_idx = scheduler.node_to_batch.get(id(node), 0)
            ir = node.ir_node
            
            # For const.materialize, show the actual engine used
            engine = ir.engine
            op = ir.op
            if engine == "const" and op == "materialize":
                actual_engine = const_encoding.get(id(node), "flow")
                op = f"{actual_engine} (const)"
                engine = actual_engine
            # Skip expanded VALU in main list - we'll count ALU separately
            elif id(node) in expanded_to_alu:
                continue  # Don't add to cycle_data, ALU counted via alu_expansion_count
            
            cycle_data[cycle].append((engine, op, batch_idx))
            
            # Track node lifetime for register pressure
            is_vector = ir.engine == "valu" or ir.op in ("vload", "vstore")
            node_info[id(node)] = {
                'start': cycle,
                'end': cycle,  # Will update with last use
                'is_vector': is_vector,
            }
    
    # Compute last use cycle for each node (when its dependents are scheduled)
    for node in dep_nodes:
        if hasattr(node, 'scheduled_index') and node.scheduled_index is not None:
            for dep in node.deps:
                if id(dep) in node_info:
                    node_info[id(dep)]['end'] = max(
                        node_info[id(dep)]['end'], 
                        node.scheduled_index
                    )

    # Compute batch stats
    batch_stats = {}
    for i, batch in enumerate(scheduler.batches):
        cycles_used = set()
        for node in batch:
            if hasattr(node, 'scheduled_index') and node.scheduled_index is not None:
                cycles_used.add(node.scheduled_index)
        if cycles_used:
            batch_stats[i] = {
                'start': min(cycles_used),
                'end': max(cycles_used),
                'nodes': len(batch),
            }

    return cycle_data, len(scheduler.batches), len(bundles), node_info, batch_stats, alu_expansion_count


def sparkline(values: list[float], width: int = 40) -> str:
    """Create a sparkline from values (0-1 range)."""
    if not values:
        return " " * width
    # Sample values to fit width
    step = max(1, len(values) // width)
    sampled = [values[i] for i in range(0, len(values), step)][:width]
    chars = []
    for v in sampled:
        idx = min(len(SPARK) - 1, int(v * (len(SPARK) - 1)))
        chars.append(SPARK[idx])
    return "".join(chars).ljust(width)


class ScheduleViz(App):
    """Interactive schedule visualization."""

    ENABLE_COMMAND_PALETTE = False

    CSS = """
    #main { height: 100%; }
    #info { height: 3; border: solid yellow; padding: 0 1; }
    #ops { height: 1fr; border: solid green; padding: 1; }
    #engines { height: 4; border: solid blue; padding: 0 1; }
    #timeline { height: 9; border: solid white; padding: 0 1; }
    #memory { height: 5; border: solid magenta; padding: 0 1; }
    #batch-stats { height: 4; border: solid cyan; padding: 0 1; }
    """

    BINDINGS = [
        Binding("up", "prev_cycle", "Prev Cycle"),
        Binding("down", "next_cycle", "Next Cycle"),
        Binding("left", "prev_batch", "Prev Batch"),
        Binding("right", "next_batch", "Next Batch"),
        Binding("pageup", "jump_back", "-10 Cycles"),
        Binding("pagedown", "jump_fwd", "+10 Cycles"),
        Binding("a", "all_batches", "All Batches"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self):
        super().__init__()
        self.cycle_data, self.num_batches, self.total_cycles, self.node_info, self.batch_stats, self.alu_exp = load_schedule_data(32)
        self.current_cycle = 0
        self.highlighted_batch = None
        self._precompute_utilization()
        self._precompute_register_pressure()

    def _precompute_register_pressure(self):
        """Compute live vectors/scalars at each cycle."""
        self.vectors_live = []
        self.scalars_live = []
        
        for c in range(self.total_cycles):
            vecs = scalars = 0
            for nid, info in self.node_info.items():
                if info['start'] <= c <= info['end']:
                    if info['is_vector']:
                        vecs += 1
                    else:
                        scalars += 1
            self.vectors_live.append(vecs)
            self.scalars_live.append(scalars)

    def _precompute_utilization(self):
        """Precompute engine utilization per cycle."""
        self.engine_util = {eng: [] for eng in ["load", "valu", "alu", "flow", "store"]}
        self.memory_pressure = []  # (loads, stores) per cycle
        
        for c in range(self.total_cycles):
            ops = self.cycle_data.get(c, [])
            counts = defaultdict(int)
            loads = stores = 0
            for engine, op, batch in ops:
                counts[engine] += 1
                if op in ("vload", "load"):
                    loads += 1
                if op == "vstore":
                    stores += 1
            
            for eng in self.engine_util:
                limit = SLOT_LIMITS.get(eng, 1)
                self.engine_util[eng].append(counts[eng] / limit if limit else 0)
            self.memory_pressure.append((loads, stores))

    def compose(self) -> ComposeResult:
        yield Header()
        yield Vertical(
            Static(id="info"),
            Static(id="ops"),
            Static(id="engines"),
            Static(id="timeline"),
            Static(id="memory"),
            Static(id="batch-stats"),
            id="main",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.update_display()

    def update_display(self) -> None:
        # Info bar
        batch_str = f"Batch {self.highlighted_batch}" if self.highlighted_batch is not None else "All"
        info = self.query_one("#info", Static)
        info.update(f"[bold]Cycle {self.current_cycle}/{self.total_cycles-1}[/] │ {batch_str} │ {self.num_batches} batches")

        # Ops table
        self._update_ops()
        
        # Engine utilization bars
        self._update_engines()
        
        # Timeline sparklines
        self._update_timeline()
        
        # Memory pressure
        self._update_memory()
        
        # Batch stats
        self._update_batch_stats()

    def _update_ops(self):
        ops_widget = self.query_one("#ops", Static)
        ops = self.cycle_data.get(self.current_cycle, [])

        table = Table(expand=True, box=None, padding=(0, 1))
        table.add_column("Engine", style="bold", width=8)
        table.add_column("Op", width=12)
        table.add_column("B", justify="center", width=3)

        for engine, op, batch_idx in sorted(ops, key=lambda x: (x[0], x[2])):
            color = BATCH_COLORS[batch_idx % len(BATCH_COLORS)]
            if self.highlighted_batch is not None and batch_idx != self.highlighted_batch:
                color = "dim"
            table.add_row(
                Text(engine, style=color),
                Text(str(op)[:12], style=color),
                Text(str(batch_idx), style=color),
            )
        ops_widget.update(table)

    def _update_engines(self):
        engines = self.query_one("#engines", Static)
        ops = self.cycle_data.get(self.current_cycle, [])
        
        # Count by engine at current cycle
        counts = defaultdict(int)
        for engine, op, batch in ops:
            counts[engine] += 1
        
        # Add expanded ALU ops
        counts["alu"] += self.alu_exp.get(self.current_cycle, 0)
        
        # Build compact horizontal bars
        bar_width = 10
        parts = []
        for eng, color, limit in [("load", "cyan", 2), ("store", "red", 2), ("valu", "yellow", 6), ("alu", "green", 12), ("flow", "magenta", 1)]:
            used = counts.get(eng, 0)
            pct = used / limit if limit else 0
            filled = min(bar_width, int(pct * bar_width))
            bar = "█" * filled + "░" * (bar_width - filled)
            warn = "[reverse]" if pct >= 1.0 else ""
            warn_end = "[/reverse]" if pct >= 1.0 else ""
            parts.append(f"[{color}]{eng:5}[/]{warn}[{color}]{bar}[/]{warn_end}[dim]{used:2}/{limit:2}[/]")
        
        # Calculate averages (need to recompute with alu_exp)
        avg_parts = []
        for eng, color in [("load", "cyan"), ("store", "red"), ("valu", "yellow"), ("alu", "green"), ("flow", "magenta")]:
            if eng == "alu":
                # Include expansions in ALU average
                total = sum(self.engine_util[eng][c] * 12 + self.alu_exp.get(c, 0) for c in range(self.total_cycles))
                avg = total / (self.total_cycles * 12) * 100 if self.total_cycles else 0
            else:
                avg = sum(self.engine_util[eng]) / len(self.engine_util[eng]) * 100 if self.engine_util[eng] else 0
            avg_parts.append(f"[{color}]{eng}:{avg:.0f}%[/]")
        
        engines.update(f"[bold]Engines[/] │ " + " ".join(parts) + "\n[dim]Avg:[/] " + " ".join(avg_parts))

    def _update_timeline(self):
        timeline = self.query_one("#timeline", Static)
        width = 50
        window = 60
        
        start = max(0, self.current_cycle - window // 2)
        end = min(self.total_cycles, start + window)
        
        lines = []
        lines.append(f"[bold]Timeline[/] (cycles {start}-{end}, [reverse]▌[/]=current)")
        
        for eng, color in [("load", "cyan"), ("valu", "yellow"), ("alu", "green"), ("flow", "magenta"), ("store", "red")]:
            util = self.engine_util[eng][start:end]
            # For ALU, add expansion counts
            if eng == "alu":
                util = [(self.engine_util[eng][c] * 12 + self.alu_exp.get(c, 0)) / 12 for c in range(start, end)]
            spark = sparkline(util, width)
            pos = self.current_cycle - start
            if 0 <= pos < len(spark):
                spark = spark[:pos] + f"[reverse]{spark[pos]}[/reverse]" + spark[pos+1:]
            avg = sum(util) / len(util) * 100 if util else 0
            lines.append(f"[{color}]{eng:5}[/] {spark} [dim]{avg:3.0f}%[/]")
        
        timeline.update("\n".join(lines))

    def _update_memory(self):
        memory = self.query_one("#memory", Static)
        width = 50
        window = 60
        
        start = max(0, self.current_cycle - window // 2)
        end = min(self.total_cycles, start + window)
        
        # Get max values for normalization
        max_vecs = max(self.vectors_live) if self.vectors_live else 1
        max_scalars = max(self.scalars_live) if self.scalars_live else 1
        
        # Build sparklines for register pressure
        vecs = [self.vectors_live[c] / max_vecs for c in range(start, end)]
        scalars = [self.scalars_live[c] / max_scalars for c in range(start, end)]
        
        vec_spark = sparkline(vecs, width)
        scalar_spark = sparkline(scalars, width)
        
        # Current cycle values
        cur_vecs = self.vectors_live[self.current_cycle] if self.current_cycle < len(self.vectors_live) else 0
        cur_scalars = self.scalars_live[self.current_cycle] if self.current_cycle < len(self.scalars_live) else 0
        
        # Calculate scratch usage: vectors use VLEN words each, scalars use 1
        cur_scratch = cur_vecs * VLEN + cur_scalars
        max_scratch = max_vecs * VLEN + max_scalars
        pct = 100 * cur_scratch / SCRATCH_SIZE
        max_pct = 100 * max_scratch / SCRATCH_SIZE
        
        lines = [
            f"[bold]Scratch[/] {cur_scratch}/{SCRATCH_SIZE} ([cyan]{pct:.0f}%[/]) Peak:{max_scratch} ([yellow]{max_pct:.0f}%[/]) │ [cyan]vec:{cur_vecs}/{max_vecs}[/] [yellow]scl:{cur_scalars}/{max_scalars}[/]",
            f"[cyan]vecs  [/] {vec_spark}",
            f"[yellow]scalar[/] {scalar_spark}",
        ]
        memory.update("\n".join(lines))

    def _update_batch_stats(self):
        stats = self.query_one("#batch-stats", Static)
        parts = []
        for i in range(self.num_batches):
            if i in self.batch_stats:
                s = self.batch_stats[i]
                color = BATCH_COLORS[i % len(BATCH_COLORS)]
                active = "●" if s['start'] <= self.current_cycle <= s['end'] else "○"
                parts.append(f"[{color}]{active}B{i}:{s['start']}-{s['end']}[/]")
        stats.update(f"[bold]Batches[/] │ " + " ".join(parts))

    def action_next_cycle(self) -> None:
        if self.current_cycle < self.total_cycles - 1:
            self.current_cycle += 1
            self.update_display()

    def action_prev_cycle(self) -> None:
        if self.current_cycle > 0:
            self.current_cycle -= 1
            self.update_display()

    def action_jump_fwd(self) -> None:
        self.current_cycle = min(self.total_cycles - 1, self.current_cycle + 10)
        self.update_display()

    def action_jump_back(self) -> None:
        self.current_cycle = max(0, self.current_cycle - 10)
        self.update_display()

    def action_next_batch(self) -> None:
        if self.highlighted_batch is None:
            self.highlighted_batch = 0
        elif self.highlighted_batch < self.num_batches - 1:
            self.highlighted_batch += 1
        self.update_display()

    def action_prev_batch(self) -> None:
        if self.highlighted_batch is None:
            self.highlighted_batch = self.num_batches - 1
        elif self.highlighted_batch > 0:
            self.highlighted_batch -= 1
        self.update_display()

    def action_all_batches(self) -> None:
        self.highlighted_batch = None
        self.update_display()


if __name__ == "__main__":
    app = ScheduleViz()
    app.run(mouse=False)
