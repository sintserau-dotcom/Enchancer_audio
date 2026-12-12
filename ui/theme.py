from tkinter import ttk

class Theme:
    BG = '#0f0f1a'
    BG2 = '#1a1a2e'
    CARD = '#16213e'
    ACCENT = '#4361ee'
    ACCENT_TEXT = '#8da2ff'
    ACCENT2 = '#7209b7'
    SUCCESS = '#06d6a0'
    WARN = '#ffd166'
    DANGER = '#ef476f'
    FG = '#e8e8e8'
    FG_DIM = '#8899aa'
    BORDER = '#2a2a4a'
    ENTRY_BG = '#1e1e3a'

    @classmethod
    def apply(cls, root):
        root.configure(bg=cls.BG)
        s = ttk.Style()
        s.theme_use('clam')
        s.configure('.', background=cls.BG, foreground=cls.FG, font=('Segoe UI', 10),
                    bordercolor=cls.BORDER, darkcolor=cls.BG2, lightcolor=cls.BG2)
        for name, kw in [
            ('TFrame', dict(background=cls.BG)),
            ('TLabel', dict(background=cls.BG, foreground=cls.FG)),
            ('TNotebook', dict(background=cls.BG, bordercolor=cls.BORDER)),
            ('TNotebook.Tab', dict(background=cls.BG2, foreground=cls.FG,
                                   font=('Segoe UI', 11, 'bold'), padding=[14, 6])),
            ('TButton', dict(font=('Segoe UI', 10, 'bold'), padding=[12, 6],
                            background=cls.ACCENT, foreground='white', bordercolor=cls.ACCENT)),
            ('TLabelframe', dict(background=cls.BG, foreground=cls.ACCENT, bordercolor=cls.BORDER)),
            ('TLabelframe.Label', dict(background=cls.BG, foreground=cls.ACCENT_TEXT,
                                       font=('Segoe UI', 10, 'bold'))),
            ('TEntry', dict(fieldbackground=cls.ENTRY_BG, foreground=cls.FG,
                           insertcolor=cls.FG, bordercolor=cls.BORDER)),
            ('TCheckbutton', dict(background=cls.BG, foreground=cls.FG)),
            ('TRadiobutton', dict(background=cls.BG, foreground=cls.FG)),
            ('Horizontal.TScale', dict(background=cls.BG, troughcolor=cls.BG2, sliderthickness=16)),
            ('TProgressbar', dict(background=cls.ACCENT, troughcolor=cls.BG2)),
            ('Header.TLabel', dict(font=('Segoe UI', 16, 'bold'), foreground=cls.ACCENT, background=cls.BG)),
            ('Sub.TLabel', dict(font=('Segoe UI', 9), foreground=cls.FG_DIM, background=cls.BG)),
            ('Hint.TLabel', dict(font=('Segoe UI', 8, 'italic'), foreground=cls.FG_DIM, background=cls.BG)),
            ('Good.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.SUCCESS, background=cls.BG)),
            ('Bad.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.DANGER, background=cls.BG)),
            ('Neutral.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.WARN, background=cls.BG)),
            ('Status.TLabel', dict(font=('Segoe UI', 9), background=cls.BG2, foreground=cls.FG_DIM)),
            ('Play.TLabel', dict(font=('Segoe UI', 11, 'bold'), foreground=cls.SUCCESS, background=cls.BG)),
            ('Val.TLabel', dict(font=('Segoe UI', 9, 'bold'), foreground=cls.WARN, background=cls.BG)),
        ]:
            s.configure(name, **kw)
        s.map('TNotebook.Tab', background=[('selected', cls.ACCENT)], foreground=[('selected', 'white')])
        s.map('TButton', background=[('active', cls.ACCENT2), ('disabled', cls.BG2)])
        s.map('TCheckbutton', background=[('active', cls.BG)])
        s.map('TRadiobutton', background=[('active', cls.BG)])

