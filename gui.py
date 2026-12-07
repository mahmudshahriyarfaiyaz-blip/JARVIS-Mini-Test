"""Tkinter GUI for JARVIS Mini.

Responsive layout: chat on the left, controls and diagnostics on the right.
Long processing runs in a background thread so the window never freezes.
"""

import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import config
import security
import storage
from brain import BrainError, StopFlag, build_request_messages, simulate_response


class JarvisMiniApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(config.WINDOW_TITLE)
        self.root.minsize(config.WINDOW_MIN_WIDTH, config.WINDOW_MIN_HEIGHT)
        self.root.configure(bg=config.COLOR_BG)
        config.ensure_dirs()

        self.settings = storage.load_settings()
        self.conversation = storage.create_conversation()
        self.stop_flag: StopFlag | None = None
        self.processing = False

        self._build_style()
        self._build_layout()
        self._refresh_model_choices()
        self._refresh_diagnostics()

    # ---- layout ----

    def _build_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=config.COLOR_BG)
        style.configure("Panel.TFrame", background=config.COLOR_BG_PANEL)
        style.configure("TLabel", background=config.COLOR_BG, foreground=config.COLOR_FG)
        style.configure("Panel.TLabel", background=config.COLOR_BG_PANEL, foreground=config.COLOR_FG)
        style.configure("Dim.TLabel", background=config.COLOR_BG_PANEL, foreground=config.COLOR_FG_DIM)
        style.configure("TButton", padding=6)
        style.configure("TCombobox", padding=4)

    def _build_layout(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=0)
        outer.rowconfigure(0, weight=1)

        # Chat area
        chat_frame = ttk.Frame(outer)
        chat_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        chat_frame.rowconfigure(0, weight=1)
        chat_frame.columnconfigure(0, weight=1)

        self.chat = tk.Text(
            chat_frame, wrap="word", state="disabled",
            bg=config.COLOR_BG_PANEL, fg=config.COLOR_FG,
            insertbackground=config.COLOR_FG, relief="flat",
            padx=10, pady=10, font=("Consolas", 10),
        )
        self.chat.grid(row=0, column=0, sticky="nsew")
        chat_scroll = ttk.Scrollbar(chat_frame, command=self.chat.yview)
        chat_scroll.grid(row=0, column=1, sticky="ns")
        self.chat.configure(yscrollcommand=chat_scroll.set)

        self.chat.tag_configure("user", foreground=config.COLOR_USER, font=("Consolas", 10, "bold"))
        self.chat.tag_configure("assistant", foreground=config.COLOR_ASSISTANT)
        self.chat.tag_configure("system", foreground=config.COLOR_FG_DIM, font=("Consolas", 9, "italic"))
        self.chat.tag_configure("error", foreground=config.COLOR_ERROR)
        self.chat.tag_configure("warn", foreground=config.COLOR_WARN)

        # Input area
        input_frame = ttk.Frame(outer)
        input_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0), padx=(0, 8))
        input_frame.columnconfigure(0, weight=1)

        self.input = tk.Text(
            input_frame, height=3, wrap="word",
            bg=config.COLOR_BG_INPUT, fg=config.COLOR_FG,
            insertbackground=config.COLOR_FG, relief="flat",
            padx=8, pady=6, font=("Consolas", 10),
        )
        self.input.grid(row=0, column=0, sticky="ew")
        self.input.bind("<Return>", self._on_enter)
        self.input.bind("<Shift-Return>", lambda e: None)

        btn_frame = ttk.Frame(input_frame)
        btn_frame.grid(row=0, column=1, sticky="ns", padx=(6, 0))

        self.send_btn = ttk.Button(btn_frame, text="Send", command=self.on_send)
        self.send_btn.pack(fill="x", pady=2)
        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self.on_stop, state="disabled")
        self.stop_btn.pack(fill="x", pady=2)
        self.clear_btn = ttk.Button(btn_frame, text="Clear", command=self.on_clear)
        self.clear_btn.pack(fill="x", pady=2)

        # Right panel
        panel = ttk.Frame(outer, style="Panel.TFrame", padding=10)
        panel.grid(row=0, column=1, rowspan=2, sticky="ns")
        panel.columnconfigure(0, weight=1)

        row = 0
        ttk.Label(panel, text="Brain", style="Panel.TLabel", font=("Segoe UI", 11, "bold")).grid(row=row, column=0, sticky="w")
        row += 1
        self.category_var = tk.StringVar(value=self.settings["category"])
        self.category_combo = ttk.Combobox(
            panel, textvariable=self.category_var,
            values=list(config.BRAIN_CATALOG.keys()), state="readonly", width=24,
        )
        self.category_combo.grid(row=row, column=0, sticky="ew", pady=(2, 6))
        self.category_combo.bind("<<ComboboxSelected>>", self._on_category_change)

        row += 1
        self.model_var = tk.StringVar(value=self.settings["model"])
        self.model_combo = ttk.Combobox(
            panel, textvariable=self.model_var, state="readonly", width=24,
        )
        self.model_combo.grid(row=row, column=0, sticky="ew", pady=(0, 10))

        row += 1
        ttk.Label(panel, text="Context mode", style="Panel.TLabel").grid(row=row, column=0, sticky="w")
        row += 1
        self.mode_var = tk.StringVar(value=self.settings["context_mode"])
        ttk.Radiobutton(panel, text="Isolated (only new message)", value=config.MODE_ISOLATED,
                        variable=self.mode_var, command=self._refresh_diagnostics).grid(row=row, column=0, sticky="w")
        row += 1
        ttk.Radiobutton(panel, text="Context (include history, approval required)", value=config.MODE_CONTEXT,
                        variable=self.mode_var, command=self._refresh_diagnostics).grid(row=row, column=0, sticky="w")

        row += 1
        ttk.Label(panel, text="Max completion tokens", style="Panel.TLabel").grid(row=row, column=0, sticky="w", pady=(10, 0))
        row += 1
        self.tokens_var = tk.StringVar(value=str(self.settings["max_completion_tokens"]))
        tokens_entry = ttk.Entry(panel, textvariable=self.tokens_var, width=12)
        tokens_entry.grid(row=row, column=0, sticky="w", pady=(2, 0))
        tokens_entry.bind("<FocusOut>", self._on_tokens_changed)
        tokens_entry.bind("<Return>", self._on_tokens_changed)

        row += 1
        self.active_token_label = ttk.Label(panel, text="", style="Dim.TLabel")
        self.active_token_label.grid(row=row, column=0, sticky="w", pady=(2, 10))

        row += 1
        ttk.Separator(panel).grid(row=row, column=0, sticky="ew", pady=6)

        row += 1
        ttk.Label(panel, text="Diagnostics", style="Panel.TLabel", font=("Segoe UI", 11, "bold")).grid(row=row, column=0, sticky="w")
        row += 1
        self.diag_text = tk.Text(
            panel, height=12, width=32, state="disabled", wrap="word",
            bg=config.COLOR_BG, fg=config.COLOR_FG_DIM,
            relief="flat", padx=6, pady=6, font=("Consolas", 9),
        )
        self.diag_text.grid(row=row, column=0, sticky="ew")

        row += 1
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(panel, textvariable=self.status_var, style="Dim.TLabel")
        status.grid(row=row, column=0, sticky="w", pady=(10, 0))

        row += 1
        ttk.Button(panel, text="New conversation", command=self.on_new).grid(row=row, column=0, sticky="ew", pady=(10, 2))
        row += 1
        ttk.Button(panel, text="Delete current conversation", command=self.on_delete_current).grid(row=row, column=0, sticky="ew")

    # ---- helpers ----

    def _refresh_model_choices(self):
        cat = self.category_var.get()
        models = config.BRAIN_CATALOG.get(cat, [])
        self.model_combo.configure(values=models)
        if self.model_var.get() not in models:
            self.model_var.set(models[0] if models else "")
        self._refresh_diagnostics()

    def _on_category_change(self, event=None):
        self._refresh_model_choices()
        self._save_settings_quiet()

    def _on_tokens_changed(self, event=None):
        try:
            n = config.validate_tokens(self.tokens_var.get())
        except ValueError as exc:
            messagebox.showerror("Invalid token limit", str(exc))
            self.tokens_var.set(str(self.settings["max_completion_tokens"]))
            return
        self.settings["max_completion_tokens"] = n
        self.tokens_var.set(str(n))
        self._save_settings_quiet()
        self._refresh_diagnostics()

    def _save_settings_quiet(self):
        self.settings["category"] = self.category_var.get()
        self.settings["model"] = self.model_var.get()
        self.settings["context_mode"] = self.mode_var.get()
        try:
            storage.save_settings(self.settings)
        except (OSError, ValueError):
            pass

    def _refresh_diagnostics(self):
        lines = [
            f"Category: {self.category_var.get()}",
            f"Model: {self.model_var.get()}",
            f"Context: {self.mode_var.get()}",
            f"Max tokens: {self.settings.get('max_completion_tokens', config.DEFAULT_MAX_COMPLETION_TOKENS)}",
            f"Messages: {len(self.conversation.get('messages', []))}",
            f"Storage: {config.CONVERSATIONS_DIR}",
            f"Processing: {'yes' if self.processing else 'no'}",
        ]
        self.diag_text.configure(state="normal")
        self.diag_text.delete("1.0", "end")
        self.diag_text.insert("1.0", "\n".join(lines))
        self.diag_text.configure(state="disabled")
        self.active_token_label.configure(
            text=f"Active limit: {self.settings.get('max_completion_tokens', config.DEFAULT_MAX_COMPLETION_TOKENS)} tokens"
        )

    def _append_chat(self, role: str, content: str, tag: str):
        self.chat.configure(state="normal")
        header = {"user": "You", "assistant": "JARVIS", "system": "System", "error": "JARVIS"}.get(role, role)
        self.chat.insert("end", f"\n{header}:\n", tag)
        self.chat.insert("end", content + "\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    # ---- events ----

    def _on_enter(self, event):
        if event.state & 0x0001:  # Shift held
            return None
        self.on_send()
        return "break"

    def on_send(self):
        if self.processing:
            return
        raw = self.input.get("1.0", "end")
        try:
            msg = security.validate_message(raw, config.MAX_MESSAGE_CHARS)
        except ValueError as exc:
            messagebox.showwarning("Cannot send", str(exc))
            return
        if security.looks_like_secret(msg):
            if not messagebox.askyesno(
                "Possible secret detected",
                "This message looks like it contains an API key or password.\n"
                "It will not be saved. Send anyway?",
            ):
                return
        display_msg = security.safe_for_storage(msg)
        history = self.conversation.get("messages", [])
        mode = self.mode_var.get()

        if mode == config.MODE_CONTEXT and history:
            preview = "\n".join(
                f"- {m.get('role','?')}: {security.safe_for_storage(str(m.get('content','')))[:120]}"
                for m in history[-10:]
            )
            if not messagebox.askyesno(
                "Approve context",
                f"Context Mode will send these {len(history)} prior message(s) plus your new message:\n\n{preview}\n\nSend now?",
            ):
                return

        try:
            request_messages = build_request_messages(msg, history, mode)
        except BrainError as exc:
            messagebox.showerror("Request error", str(exc))
            return

        self._append_chat("user", display_msg, "user")
        self.input.delete("1.0", "end")

        self.processing = True
        self.stop_flag = StopFlag()
        self.send_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Processing…")
        self._refresh_diagnostics()

        threading.Thread(target=self._run_brain, args=(request_messages, display_msg), daemon=True).start()

    def _run_brain(self, request_messages: list[dict], user_display: str):
        try:
            result = simulate_response(
                self.category_var.get(),
                self.model_var.get(),
                request_messages,
                self.settings["max_completion_tokens"],
                stop_flag=self.stop_flag,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced to UI on purpose
            self.root.after(0, self._on_brain_error, exc, user_display)
            return
        self.root.after(0, self._on_brain_done, result, user_display)

    def _on_brain_error(self, exc, user_display):
        self.processing = False
        self.send_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("Error")
        self._append_chat("error", f"Request failed: {exc}", "error")
        self._refresh_diagnostics()

    def _on_brain_done(self, result, user_display):
        self.processing = False
        self.send_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        if result.get("stopped"):
            self.status_var.set("Stopped")
            self._append_chat(
                "system",
                "Response stopped by user. Partial output shown above is incomplete and is not a completed answer.",
                "warn",
            )
            self._refresh_diagnostics()
            return
        content = result.get("content", "")
        self._append_chat("assistant", content, "assistant")
        storage.append_message(self.conversation, "user", user_display)
        storage.append_message(self.conversation, "assistant", content)
        try:
            storage.save_conversation(self.conversation["id"], self.conversation)
        except (OSError, ValueError) as exc:
            self._append_chat("error", f"Could not save conversation: {exc}", "error")
        self.status_var.set("Ready")
        self._refresh_diagnostics()

    def on_stop(self):
        if self.stop_flag is not None:
            self.stop_flag.stop()
            self.status_var.set("Stopping…")

    def on_clear(self):
        if messagebox.askyesno("Clear chat", "Clear the on-screen conversation? Saved data is unchanged."):
            self.chat.configure(state="normal")
            self.chat.delete("1.0", "end")
            self.chat.configure(state="disabled")

    def on_new(self):
        if self.processing:
            messagebox.showinfo("Busy", "Please wait for the current response to finish.")
            return
        self.conversation = storage.create_conversation()
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.status_var.set("New conversation")
        self._refresh_diagnostics()

    def on_delete_current(self):
        cid = self.conversation.get("id")
        if not cid:
            return
        if not messagebox.askyesno(
            "Delete conversation",
            f"Permanently delete conversation {cid[:8]}…?\nThis cannot be undone.",
        ):
            return
        if storage.delete_conversation(cid):
            self.conversation = storage.create_conversation()
            self.chat.configure(state="normal")
            self.chat.delete("1.0", "end")
            self.chat.configure(state="disabled")
            self.status_var.set("Deleted")
        else:
            messagebox.showerror("Delete failed", "The conversation could not be deleted.")
        self._refresh_diagnostics()


def launch():
    root = tk.Tk()
    JarvisMiniApp(root)
    root.mainloop()