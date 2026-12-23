from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BenchmarkTask:
    id: str
    title: str
    top_module: str
    bug_category: str
    rtl_code: str
    tb_code: str

    def to_dict(self) -> dict:
        return asdict(self)


TASKS: list[BenchmarkTask] = [
    BenchmarkTask(
        id="mux_latch",
        title="4-to-1 Mux Missing Default (Inferred Latch)",
        top_module="mux_latch",
        bug_category="synthesis_latch",
        rtl_code="""module mux_latch (
    input  logic [1:0] sel,
    input  logic [3:0] a,
    input  logic [3:0] b,
    input  logic [3:0] c,
    output logic [3:0] y
);
    always @* begin
        case (sel)
            2'b00: y = a;
            2'b01: y = b;
            2'b10: y = c;
        endcase
    end
endmodule
""",
        tb_code="""module tb;
    logic [1:0] sel;
    logic [3:0] a, b, c, y;
    mux_latch dut(.sel(sel), .a(a), .b(b), .c(c), .y(y));
    initial begin
        a = 4'd3; b = 4'd7; c = 4'd11;
        sel = 2'b00; #1; if (y !== 4'd3) begin $display("FAIL sel=00 got %0d", y); $fatal(1); end
        sel = 2'b01; #1; if (y !== 4'd7) begin $display("FAIL sel=01 got %0d", y); $fatal(1); end
        sel = 2'b10; #1; if (y !== 4'd11) begin $display("FAIL sel=10 got %0d", y); $fatal(1); end
        sel = 2'b11; #1; if (y !== 4'd0) begin $display("FAIL sel=11 expected 0 got %0d", y); $fatal(1); end
        $display("PASS mux_latch");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="counter_reset",
        title="4-Bit Counter Missing Synchronous Reset",
        top_module="counter_reset",
        bug_category="reset_x_prop",
        rtl_code="""module counter_reset (
    input  logic       clk,
    input  logic       rst,
    input  logic       en,
    output logic [3:0] cnt
);
    always @(posedge clk) begin
        cnt <= en ? (cnt + 4'd1) : cnt;
    end
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, en = 0;
    logic [3:0] cnt;
    always #5 clk = ~clk;
    counter_reset dut(.clk(clk), .rst(rst), .en(en), .cnt(cnt));
    initial begin
        @(posedge clk); #1;
        if (cnt !== 4'd0) begin $display("FAIL reset expected 0 got %b", cnt); $fatal(1); end
        rst = 0; en = 1;
        repeat (3) @(posedge clk);
        #1;
        if (cnt !== 4'd3) begin $display("FAIL count expected 3 got %0d", cnt); $fatal(1); end
        rst = 1; @(posedge clk); #1;
        if (cnt !== 4'd0) begin $display("FAIL re-reset expected 0 got %0d", cnt); $fatal(1); end
        $display("PASS counter_reset");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="shift_blocking",
        title="3-Stage Shift Register Using Blocking Assignments",
        top_module="shift_blocking",
        bug_category="blocking_in_seq",
        rtl_code="""module shift_blocking (
    input  logic clk,
    input  logic rst,
    input  logic din,
    output logic dout
);
    logic s0, s1, s2;
    always @(posedge clk) begin
        if (rst) begin
            s0 <= 1'b0;
            s1 <= 1'b0;
            s2 <= 1'b0;
        end else begin
            s0 = din;
            s1 = s0;
            s2 = s1;
        end
    end
    assign dout = s2;
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, din = 0, dout;
    always #5 clk = ~clk;
    shift_blocking dut(.clk(clk), .rst(rst), .din(din), .dout(dout));
    initial begin
        @(posedge clk); #1; rst = 0;
        din = 1; @(posedge clk); #1;
        if (dout !== 1'b0) begin $display("FAIL cycle 1 expected 0 got %b", dout); $fatal(1); end
        din = 0; @(posedge clk); #1;
        if (dout !== 1'b0) begin $display("FAIL cycle 2 expected 0 got %b", dout); $fatal(1); end
        @(posedge clk); #1;
        if (dout !== 1'b1) begin $display("FAIL cycle 3 expected 1 got %b", dout); $fatal(1); end
        @(posedge clk); #1;
        if (dout !== 1'b0) begin $display("FAIL cycle 4 expected 0 got %b", dout); $fatal(1); end
        $display("PASS shift_blocking");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="adder_width",
        title="4-Bit Adder Truncating Carry-Out",
        top_module="adder_width",
        bug_category="bit_width",
        rtl_code="""module adder_width (
    input  logic [3:0] a,
    input  logic [3:0] b,
    output logic [4:0] sum
);
    assign sum = (a + b) & 4'hF;
endmodule
""",
        tb_code="""module tb;
    logic [3:0] a, b;
    logic [4:0] sum;
    adder_width dut(.a(a), .b(b), .sum(sum));
    initial begin
        a = 4'd9; b = 4'd10; #1;
        if (sum !== 5'd19) begin $display("FAIL sum carry expected 19 got %0d", sum); $fatal(1); end
        a = 4'd15; b = 4'd15; #1;
        if (sum !== 5'd30) begin $display("FAIL sum max expected 30 got %0d", sum); $fatal(1); end
        $display("PASS adder_width");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="syntax_semi",
        title="Combinational Logic Missing Semicolon Syntax Error",
        top_module="syntax_semi",
        bug_category="syntax_error",
        rtl_code="""module syntax_semi (
    input  logic a,
    input  logic b,
    input  logic c,
    output logic y
);
    logic ab;
    assign ab = a & b
    assign y = ab | c;
endmodule
""",
        tb_code="""module tb;
    logic a, b, c, y;
    syntax_semi dut(.a(a), .b(b), .c(c), .y(y));
    initial begin
        a = 1; b = 1; c = 0; #1; if (y !== 1'b1) begin $display("FAIL 110"); $fatal(1); end
        a = 1; b = 0; c = 0; #1; if (y !== 1'b0) begin $display("FAIL 100"); $fatal(1); end
        a = 0; b = 0; c = 1; #1; if (y !== 1'b1) begin $display("FAIL 001"); $fatal(1); end
        $display("PASS syntax_semi");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="edge_detector",
        title="Rising-Edge Detector Wrong Polarity",
        top_module="edge_detector",
        bug_category="polarity",
        rtl_code="""module edge_detector (
    input  logic clk,
    input  logic rst,
    input  logic sig_in,
    output logic rise
);
    logic prev_sig;
    always @(posedge clk) begin
        if (rst) prev_sig <= 1'b0;
        else     prev_sig <= sig_in;
    end
    assign rise = sig_in & prev_sig;
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, sig_in = 0, rise;
    always #5 clk = ~clk;
    edge_detector dut(.clk(clk), .rst(rst), .sig_in(sig_in), .rise(rise));
    initial begin
        @(posedge clk); #1; rst = 0;
        sig_in = 1; #1;
        if (rise !== 1'b1) begin $display("FAIL rising edge expected 1 got %b", rise); $fatal(1); end
        @(posedge clk); #1;
        if (rise !== 1'b0) begin $display("FAIL plateau expected 0 got %b", rise); $fatal(1); end
        sig_in = 0; @(posedge clk); #1;
        if (rise !== 1'b0) begin $display("FAIL falling expected 0 got %b", rise); $fatal(1); end
        $display("PASS edge_detector");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="priority_enc",
        title="4-to-2 Priority Encoder Inverted Order",
        top_module="priority_enc",
        bug_category="control_order",
        rtl_code="""module priority_enc (
    input  logic [3:0] req,
    output logic [1:0] idx,
    output logic       valid
);
    always @* begin
        idx = 2'd0;
        valid = 1'b0;
        if (req[0]) begin idx = 2'd0; valid = 1'b1; end
        else if (req[1]) begin idx = 2'd1; valid = 1'b1; end
        else if (req[2]) begin idx = 2'd2; valid = 1'b1; end
        else if (req[3]) begin idx = 2'd3; valid = 1'b1; end
    end
endmodule
""",
        tb_code="""module tb;
    logic [3:0] req;
    logic [1:0] idx;
    logic valid;
    priority_enc dut(.req(req), .idx(idx), .valid(valid));
    initial begin
        req = 4'b0000; #1; if (valid !== 1'b0) begin $display("FAIL idle"); $fatal(1); end
        req = 4'b1011; #1; if (valid !== 1'b1 || idx !== 2'd3) begin $display("FAIL 1011 got %0d", idx); $fatal(1); end
        req = 4'b0101; #1; if (valid !== 1'b1 || idx !== 2'd2) begin $display("FAIL 0101 got %0d", idx); $fatal(1); end
        req = 4'b0010; #1; if (valid !== 1'b1 || idx !== 2'd1) begin $display("FAIL 0010 got %0d", idx); $fatal(1); end
        $display("PASS priority_enc");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="fifo_count",
        title="Synchronous FIFO Count Simultaneous R/W Bug",
        top_module="fifo_count",
        bug_category="fifo_protocol",
        rtl_code="""module fifo_count (
    input  logic       clk,
    input  logic       rst,
    input  logic       wr_en,
    input  logic       rd_en,
    output logic [3:0] count
);
    wire do_wr = wr_en && (count < 4'd8);
    wire do_rd = rd_en && (count > 4'd0);
    always @(posedge clk) begin
        if (rst) begin
            count <= 4'd0;
        end else begin
            if (do_wr) count <= count + 1'b1;
            else if (do_rd) count <= count - 1'b1;
        end
    end
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, wr_en = 0, rd_en = 0;
    logic [3:0] count;
    always #5 clk = ~clk;
    fifo_count dut(.clk(clk), .rst(rst), .wr_en(wr_en), .rd_en(rd_en), .count(count));
    initial begin
        @(posedge clk); #1; rst = 0;
        wr_en = 1; rd_en = 0; repeat (2) @(posedge clk); #1;
        if (count !== 4'd2) begin $display("FAIL fill expected 2 got %0d", count); $fatal(1); end
        wr_en = 1; rd_en = 1; @(posedge clk); #1;
        if (count !== 4'd2) begin $display("FAIL simul rw expected 2 got %0d", count); $fatal(1); end
        wr_en = 0; rd_en = 1; @(posedge clk); #1;
        if (count !== 4'd1) begin $display("FAIL drain expected 1 got %0d", count); $fatal(1); end
        $display("PASS fifo_count");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="axis_valid_hold",
        title="AXI-Stream Output Drops TVALID During Backpressure",
        top_module="axis_valid_hold",
        bug_category="axi_protocol",
        rtl_code="""module axis_valid_hold (
    input  logic       clk,
    input  logic       rst,
    input  logic       s_valid,
    input  logic [7:0] s_data,
    input  logic       m_ready,
    output logic       m_valid,
    output logic [7:0] m_data
);
    always @(posedge clk) begin
        if (rst) begin
            m_valid <= 1'b0;
            m_data  <= 8'd0;
        end else begin
            m_valid <= s_valid;
            if (s_valid) m_data <= s_data;
        end
    end
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, s_valid = 0, m_ready = 0, m_valid;
    logic [7:0] s_data = 0, m_data;
    always #5 clk = ~clk;
    axis_valid_hold dut(
        .clk(clk), .rst(rst), .s_valid(s_valid), .s_data(s_data),
        .m_ready(m_ready), .m_valid(m_valid), .m_data(m_data)
    );
    initial begin
        @(posedge clk); #1; rst = 0;
        s_valid = 1; s_data = 8'hA5; m_ready = 0;
        @(posedge clk); #1;
        if (m_valid !== 1'b1 || m_data !== 8'hA5) begin $display("FAIL load"); $fatal(1); end
        s_valid = 0; s_data = 8'h00; m_ready = 0;
        @(posedge clk); #1;
        if (m_valid !== 1'b1 || m_data !== 8'hA5) begin $display("FAIL hold valid under stall"); $fatal(1); end
        m_ready = 1; @(posedge clk); #1;
        if (m_valid !== 1'b0) begin $display("FAIL release after ready"); $fatal(1); end
        $display("PASS axis_valid_hold");
        $finish;
    end
endmodule
""",
    ),
    BenchmarkTask(
        id="fsm_seq101",
        title="Overlapping 101 Sequence Detector FSM Bug",
        top_module="fsm_seq101",
        bug_category="fsm_transition",
        rtl_code="""module fsm_seq101 (
    input  logic clk,
    input  logic rst,
    input  logic din,
    output logic detected
);
    localparam [1:0] S0 = 2'd0, S1 = 2'd1, S10 = 2'd2;
    logic [1:0] state, next_state;

    always @(posedge clk) begin
        if (rst) state <= S0;
        else     state <= next_state;
    end

    always @* begin
        next_state = S0;
        detected = 1'b0;
        case (state)
            S0: next_state = din ? S1 : S0;
            S1: next_state = din ? S1 : S10;
            S10: begin
                if (din) begin
                    detected = 1'b1;
                    next_state = S0;
                end else begin
                    next_state = S0;
                end
            end
            default: next_state = S0;
        endcase
    end
endmodule
""",
        tb_code="""module tb;
    logic clk = 0, rst = 1, din = 0, detected;
    int hits = 0;
    always #5 clk = ~clk;
    fsm_seq101 dut(.clk(clk), .rst(rst), .din(din), .detected(detected));
    initial begin
        @(posedge clk); #1; rst = 0;
        // Stream 1-0-1-0-1 (contains 2 overlapping '101' sequences)
        din = 1; @(posedge clk); #1;
        din = 0; @(posedge clk); #1;
        din = 1; #1; if (detected) hits = hits + 1; @(posedge clk); #1;
        din = 0; @(posedge clk); #1;
        din = 1; #1; if (detected) hits = hits + 1; @(posedge clk); #1;
        if (hits !== 2) begin $display("FAIL overlap expected 2 hits got %0d", hits); $fatal(1); end
        $display("PASS fsm_seq101");
        $finish;
    end
endmodule
""",
    ),
]


def get_task(task_id: str) -> BenchmarkTask | None:
    for task in TASKS:
        if task.id == task_id:
            return task
    return None
