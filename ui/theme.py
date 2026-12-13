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
    # Border for containers and card edges. Indicators need their own, brighter
    # value: an unchecked box is a filled square whose only job is to be seen,
    # and #2a2a4a on the #0f0f1a background measures 1.39:1, below the 3:1 that
    # WCAG sets for non-text UI. #5c5c85 measures 3.01:1.
    BORDER = '#2a2a4a'
    CONTROL_BORDER = '#5c5c85'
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
            # The indicator colours are not decoration. Under 'clam' the
            # indicator defaults to a light sunken square, so on this dark
            # background all three checkboxes on the restoration tab rendered as
            # small black squares with no visible tick and no visible label
            # contrast - they looked broken. Setting the indicator and its
            # selected state explicitly is what makes them readable.
            # Only options that this element actually declares are set here.
            # ttk raises TclError for an unknown style option, so an invented
            # name such as -focuscolor would crash every start of the app.
            ('TCheckbutton', dict(background=cls.BG, foreground=cls.FG,
                                  indicatorbackground=cls.CONTROL_BORDER,
                                  indicatorforeground=cls.SUCCESS)),
            ('TRadiobutton', dict(background=cls.BG, foreground=cls.FG,
                                  indicatorbackground=cls.ENTRY_BG,
                                  indicatorforeground=cls.SUCCESS)),
            # A combobox under 'clam' keeps a white field: the light text used
            # everywhere else then disappears into it, which is why the preset
            # chooser looked like an empty white rectangle.
            ('TCombobox', dict(fieldbackground=cls.ENTRY_BG, background=cls.BG2,
                               foreground=cls.FG, arrowcolor=cls.ACCENT_TEXT,
                               bordercolor=cls.BORDER, lightcolor=cls.BG2,
                               darkcolor=cls.BG2, insertcolor=cls.FG,
                               padding=4)),
            ('ComboboxPopdownFrame', dict(background=cls.BORDER,
                                          bordercolor=cls.BORDER)),
            # Under clam the scale's slider is sized from -sliderlength
            # (how long) and -arrowsize (how thick), both defaulting to the
            # scrollbar thickness of 14 px. A 14 px tick bar on a dark trough
            # reads as a missing thumb, which is how it looked in the window.
            # -sliderthickness is not an option of this element; it is accepted
            # only because the widget parser goes through, so it is not used.
            ('Horizontal.TScale', dict(background=cls.BG, troughcolor=cls.BG2,
                                       sliderlength=34, arrowsize=20,
                                       bordercolor=cls.BORDER,
                                       lightcolor=cls.ACCENT_TEXT,
                                       darkcolor=cls.BG2)),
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
        # The indicator is a white square with a black tick unless it is
        # remapped; only -background, -foreground, -indicatorbackground and
        # -indicatorforeground are configurable on it here. The tick is drawn
        # in -indicatorforeground on top of -indicatorbackground, so the two
        # must differ: a check that sets both to SUCCESS would draw a green
        # tick on a green square, i.e. nothing at all.
        s.map('TCheckbutton', background=[('active', cls.BG)],
              foreground=[('disabled', cls.FG_DIM)],
              indicatorbackground=[('selected', cls.SUCCESS),
                                   ('pressed', cls.ACCENT),
                                   ('active', cls.ACCENT_TEXT)],
              indicatorforeground=[('selected', cls.BG),
                                   ('disabled', cls.FG_DIM)])
        s.map('TRadiobutton', background=[('active', cls.BG)],
              indicatorbackground=[('selected', cls.SUCCESS),
                                   ('pressed', cls.ACCENT),
                                   ('active', cls.ACCENT_TEXT)],
              indicatorforeground=[('selected', cls.BG),
                                   ('disabled', cls.FG_DIM)])
        # 'clam' itself maps readonly Comboboxes back to the light frame colour
        # and swaps the text to the selection colour on focus, which is what
        # made the preset list look like an empty white box. These maps come
        # after theme_use(), so they win.
        s.map('TCombobox', fieldbackground=[('readonly', cls.ENTRY_BG),
                                            ('disabled', cls.BG2)],
              foreground=[('readonly', cls.FG),
                          ('disabled', cls.FG_DIM)],
              background=[('active', cls.BG2), ('pressed', cls.BG2),
                          ('readonly', cls.BG2)],
              arrowcolor=[('active', cls.SUCCESS)],
              bordercolor=[('focus', cls.ACCENT)])
        # The dropdown list is a Tk listbox, not a ttk widget, so it is styled
        # through the option database rather than through the ttk style.
        root.option_add('*TCombobox*Listbox.background', cls.ENTRY_BG)
        root.option_add('*TCombobox*Listbox.foreground', cls.FG)
        root.option_add('*TCombobox*Listbox.selectBackground', cls.ACCENT)
        root.option_add('*TCombobox*Listbox.selectForeground', 'white')

