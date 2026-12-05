#!/usr/bin/env python
"""
pipelines/chat_gui.py

對話 GUI：選模型（base / packed / 已訓練 run）+ checkpoint，選人格或 system prompt，多輪對話。
`python run.py chat`（不帶 run_id）開的就是這個；帶 run_id 仍走終端版 chat.py。

全部復用既有程式，不另寫一份：
  模型清單 / 預設 checkpoint  MLOps/model_registry.model_choices / default_checkpoint（dc_bot 同一份）
  載入模型                    MLOps/model_loader.load_model
  生成                        MLOps/chat.generate_reply（套 chat template + GENERATION_CONFIG）
  人格 / system 匯入          _gui_common.build_prompt_picker（data/personas、data/system_prompts、任意檔）

載入與生成都在背景執行緒跑，視窗不會卡住；一次只跑一件事（單 GPU）。
system prompt 改了從下一則訊息起生效（對話歷史保留；要重來按「清空對話」）。
"""
import queue
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _gui_common import build_prompt_picker, scrolled_text  # noqa: E402  （順帶把 MLOps 放上 sys.path）
from model_registry import model_choices, default_checkpoint  # noqa: E402


def _label(c: dict) -> str:
    return f"[{c['kind']}·{c['phase']}] {c['id']}"


def main():
    import tkinter as tk
    from tkinter import ttk, messagebox

    root = tk.Tk()
    root.title("對話 — 選模型 / 人格")
    root.geometry("900x860")
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)

    st = {"model": None, "tok": None, "label": "", "history": [], "busy": False}
    jobs: "queue.Queue" = queue.Queue()   # 背景執行緒 → 主執行緒的回呼

    # ── 模型 ──────────────────────────────────────────────────────────────
    choices = model_choices()
    by_label = {_label(c): c for c in choices}
    mrow = ttk.Frame(frm); mrow.pack(fill="x")
    ttk.Label(mrow, text="模型").pack(side="left")
    model_var = tk.StringVar()
    model_box = ttk.Combobox(mrow, textvariable=model_var, values=list(by_label),
                             state="readonly", width=58)
    model_box.pack(side="left", padx=4)

    def refresh_models():
        # 每次展開下拉都重新掃描：GUI 開著時新開的 run / 新存的 checkpoint 也看得到
        by_label.clear()
        by_label.update({_label(c): c for c in model_choices()})
        model_box["values"] = list(by_label)
        c = by_label.get(model_var.get())
        if c and c["kind"] == "run":       # 只更新 checkpoint 選項，不動已選的那個
            ckpt_box["values"] = c["ckpts"]
    model_box.configure(postcommand=refresh_models)
    ttk.Label(mrow, text="checkpoint").pack(side="left", padx=(8, 2))
    ckpt_var = tk.StringVar(value="final")
    ckpt_box = ttk.Combobox(mrow, textvariable=ckpt_var, values=["final"], state="readonly", width=16)
    ckpt_box.pack(side="left")
    load_btn = ttk.Button(mrow, text="載入模型")
    load_btn.pack(side="left", padx=6)
    note_var = tk.StringVar()
    ttk.Label(frm, textvariable=note_var, foreground="#666").pack(anchor="w")

    def on_model(*_):
        c = by_label.get(model_var.get())
        if not c:
            return
        note_var.set(c["note"])
        if c["kind"] == "run":
            ckpt_box["values"] = c["ckpts"]
            ckpt_var.set(default_checkpoint(c["id"]))
        else:
            ckpt_box["values"] = ["final"]
            ckpt_var.set("final")
    model_box.bind("<<ComboboxSelected>>", on_model)

    # ── system prompt（人格 / system 庫 / 任意檔）───────────────────────────
    ttk.Label(frm, text="system prompt（留空＝不帶 system；改了從下一則起生效）",
              font=("", 10, "bold")).pack(anchor="w", pady=(8, 0))
    sys_frame, system_box = scrolled_text(frm, height=5)
    build_prompt_picker(frm, root, system_box, kinds=("人格", "system")).pack(fill="x", pady=(2, 0))
    sys_frame.pack(fill="x", pady=(2, 6))
    try:
        from chat_config import CHAT_CONFIG
        system_box.insert("1.0", CHAT_CONFIG.get("system_prompt", ""))
    except Exception:
        pass

    # ── 對話區 ────────────────────────────────────────────────────────────
    log_frame, log = scrolled_text(frm, height=18, state="disabled")
    log_frame.pack(fill="both", expand=True)
    log.tag_configure("user", foreground="#0a4d8c", font=("", 10, "bold"))
    log.tag_configure("bot", foreground="#222")
    log.tag_configure("info", foreground="#888")

    def append(text: str, tag: str):
        log.configure(state="normal")
        log.insert("end", text + "\n\n", tag)
        log.configure(state="disabled")
        log.see("end")

    irow = ttk.Frame(frm); irow.pack(fill="x", pady=(6, 0))
    entry = tk.Text(irow, height=3, wrap="word")
    entry.pack(side="left", fill="x", expand=True)
    bcol = ttk.Frame(irow); bcol.pack(side="left", padx=(6, 0))
    send_btn = ttk.Button(bcol, text="送出（Enter）")
    send_btn.pack(fill="x")
    clear_btn = ttk.Button(bcol, text="清空對話")
    clear_btn.pack(fill="x", pady=(4, 0))
    status_var = tk.StringVar(value="請先選模型並按「載入模型」。Shift+Enter 換行。")
    ttk.Label(frm, textvariable=status_var, foreground="#036").pack(anchor="w", pady=(4, 0))

    # ── 背景工作 ───────────────────────────────────────────────────────────
    def set_busy(on: bool, msg: str = ""):
        st["busy"] = on
        for b in (load_btn, send_btn):
            b.configure(state="disabled" if on else "normal")
        if msg:
            status_var.set(msg)

    def run_bg(work, done):
        """work() 在背景跑；done(result, error) 回主執行緒執行。"""
        def target():
            try:
                jobs.put((done, work(), None))
            except Exception as e:  # noqa: BLE001
                jobs.put((done, None, e))
        threading.Thread(target=target, daemon=True).start()

    def pump():
        while not jobs.empty():
            done, res, err = jobs.get()
            done(res, err)
        root.after(100, pump)

    def do_load():
        c = by_label.get(model_var.get())
        if not c or st["busy"]:
            return
        mid, ck = c["id"], ckpt_var.get() or "final"
        set_busy(True, f"載入 {mid}（{ck}）中…")

        def work():
            from model_loader import load_model
            if st["model"] is not None:          # 先放掉上一個模型的顯存
                st["model"] = st["tok"] = None
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return load_model(mid, ck)

        def done(res, err):
            model, tok = res if res else (None, None)
            if err or model is None or tok is None:
                set_busy(False, "載入失敗")
                messagebox.showerror("載入失敗", str(err or f"無法載入 {mid}"))
                return
            st.update(model=model, tok=tok, label=mid if ck == "final" else f"{mid}/{ck}", history=[])
            set_busy(False, f"已載入 {st['label']}，可以開始對話。")
            append(f"── 已載入 {st['label']}（對話已重置）──", "info")
        run_bg(work, done)

    def do_send(*_):
        text = entry.get("1.0", "end").strip()
        if not text or st["busy"]:
            return "break"
        if st["model"] is None:
            messagebox.showinfo("尚未載入", "請先選模型並按「載入模型」。")
            return "break"
        entry.delete("1.0", "end")
        append(f"你：{text}", "user")
        st["history"].append({"role": "user", "content": text})
        system = system_box.get("1.0", "end").strip()
        set_busy(True, "生成中…")

        def work():
            from chat import generate_reply
            return generate_reply(st["model"], st["tok"], list(st["history"]), system)

        def done(reply, err):
            if err:
                st["history"].pop()
                set_busy(False, "生成失敗")
                append(f"（生成失敗：{err}）", "info")
                return
            st["history"].append({"role": "assistant", "content": reply})
            append(f"模型：{reply.strip()}", "bot")
            set_busy(False, f"{st['label']}　|　對話 {len(st['history']) // 2} 輪")
        run_bg(work, done)
        return "break"

    def do_clear():
        st["history"] = []
        log.configure(state="normal"); log.delete("1.0", "end"); log.configure(state="disabled")
        status_var.set("已清空對話。" + (f"（模型：{st['label']}）" if st["label"] else ""))

    load_btn.configure(command=do_load)
    send_btn.configure(command=do_send)
    clear_btn.configure(command=do_clear)
    entry.bind("<Return>", do_send)
    entry.bind("<Shift-Return>", lambda e: None)   # Shift+Enter：照常換行

    pump()
    root.mainloop()


if __name__ == "__main__":
    main()
