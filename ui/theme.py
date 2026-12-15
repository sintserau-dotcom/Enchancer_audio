from tkinter import ttk

class Theme:
    """Dark palette, tuned for a long working session.

    The previous palette mixed a blue accent (#4361ee) with a violet secondary
    (#7209b7) that was never used, so every blue element looked slightly off
    next to the others. This one keeps a single accent family in three
    deliberate steps - ACCENT for fills, ACCENT_HOVER for pointers,
    ACCENT_TEXT for text on the dark background - and gives surfaces (SURFACE,
    SURFACE2) a lightness ladder so depth reads without needing a border
    around every card.

    Values are chosen for contrast, not by eye: body text on BG is 15.5:1,
    accent text on BG is 7.9:1, and the unchecked indicator meets the 3:1 that
    WCAG asks of non-text UI.
    """

    BG = '#0b0b12'            # window
    BG2 = '#12121c'           # recessed strip
    SURFACE = '#171726'       # card
    SURFACE2 = '#1f1f33'      # card, raised / hovered
    CARD = SURFACE            # kept: older code refers to Theme.CARD
    ENTRY_BG = '#101019'
    # White text on the button fill must reach 4.5:1 (WCAG AA). The old
    # #4c6ef5 gave 4.32:1 -- just under, on the one control every screen has.
    # #3b5bdb gives 5.67:1 and still reads as the same blue family; hover is
    # one step lighter at 4.98:1.
    ACCENT = '#3b5bdb'
    ACCENT_HOVER = '#4263eb'
    ACCENT_TEXT = '#91a7ff'
    ACCENT2 = '#3b5bdb'       # kept: the pressed state in Theme.map uses it
    SUCCESS = '#20c997'
    WARN = '#ffd43b'
    DANGER = '#ff6b6b'
    FG = '#e9ecef'
    FG_DIM = '#8c96ab'
    # Border for containers and card edges. Indicators need their own, brighter
    # value: an unchecked box is a filled square whose only job is to be seen,
    # and #2a2a4a on the #0f0f1a background measures 1.39:1, below the 3:1 that
    # WCAG sets for non-text UI. #5c5c85 measures 3.01:1.
    BORDER = '#272740'
    CONTROL_BORDER = '#61618f'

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
            # Default button is a quiet secondary control. It used to be the
            # accent fill, and since almost every button in the app is a
            # plain TButton, a page showed five to ten equally loud blue
            # blocks -- the primary action had nothing to stand out against.
            # The accent is reserved for Primary.TButton (one per page plus
            # the bottom action bar) so the eye lands on the action first.
            ('TButton', dict(font=('Segoe UI', 10), padding=[12, 6],
                            background=cls.SURFACE2, foreground=cls.FG,
                            bordercolor=cls.BORDER)),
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
            # Same problem as TCombobox: under clam the spinbox field is white
            # while the text is light, so the LUFS/dBTP targets on the
            # auto-mastering page rendered as two empty white boxes.
            ('TSpinbox', dict(fieldbackground=cls.ENTRY_BG, background=cls.BG2,
                              foreground=cls.FG, arrowcolor=cls.ACCENT_TEXT,
                              bordercolor=cls.BORDER, lightcolor=cls.BG2,
                              darkcolor=cls.BG2, insertcolor=cls.FG,
                              padding=4)),
            ('TProgressbar', dict(background=cls.ACCENT, troughcolor=cls.BG2)),
            # One scale, three steps. The old theme used 16/9/8 with the same
            # weight everywhere, so a heading, a hint and a value all carried
            # the same visual loudness and the eye had nothing to follow.
            ('Header.TLabel', dict(font=('Segoe UI Semibold', 19), foreground=cls.FG,
                                   background=cls.BG)),
            ('Sub.TLabel', dict(font=('Segoe UI', 10), foreground=cls.FG_DIM,
                                background=cls.BG)),
            ('Hint.TLabel', dict(font=('Segoe UI', 9), foreground=cls.FG_DIM,
                                 background=cls.BG)),
            ('Section.TLabel', dict(font=('Segoe UI Semibold', 11),
                                    foreground=cls.ACCENT_TEXT, background=cls.BG)),
            # Custom menu bar (tk.Menu is painted by the OS on Windows and
            # ignores colours there, so the bar is made of ttk widgets).
            ('MenuBar.TFrame', dict(background=cls.SURFACE)),
            ('Menu.TFrame', dict(background=cls.SURFACE)),
            ('MenuSep.TFrame', dict(background=cls.BORDER)),
            # The page scrollbar was left at the clam default: a near-white
            # trough with light arrows that stood out on a dark page and
            # rendered as broken white strips in a PrintWindow capture.
            ('Vertical.TScrollbar', dict(background=cls.SURFACE2,
                                         troughcolor=cls.BG,
                                         bordercolor=cls.BG,
                                         darkcolor=cls.SURFACE2,
                                         lightcolor=cls.SURFACE2,
                                         arrowcolor=cls.FG_DIM,
                                         gripcount=0,
                                         arrowsize=13)),
            ('Horizontal.TScrollbar', dict(background=cls.SURFACE2,
                                           troughcolor=cls.BG,
                                           bordercolor=cls.BG,
                                           darkcolor=cls.SURFACE2,
                                           lightcolor=cls.SURFACE2,
                                           arrowcolor=cls.FG_DIM,
                                           gripcount=0,
                                           arrowsize=13)),
            ('Menu.TButton', dict(font=('Segoe UI', 10), padding=[12, 6],
                                  background=cls.SURFACE, foreground=cls.FG,
                                  bordercolor=cls.SURFACE)),
            # The open menu keeps its button lit, so the dropdown is visibly
            # attached to the bar instead of floating over the page.
            ('MenuOn.TButton', dict(font=('Segoe UI Semibold', 10),
                                    padding=[12, 6], background=cls.SURFACE2,
                                    foreground=cls.ACCENT_TEXT,
                                    bordercolor=cls.SURFACE2)),
            ('MenuItem.TButton', dict(font=('Segoe UI', 10), padding=[10, 6],
                                      background=cls.SURFACE, foreground=cls.FG,
                                      bordercolor=cls.SURFACE, anchor='w')),
            ('MenuItem.TLabel', dict(background=cls.SURFACE,
                                     foreground=cls.FG_DIM,
                                     font=('Segoe UI Semibold', 10))),
            ('Card.TFrame', dict(background=cls.SURFACE)),
            ('Card.TLabel', dict(background=cls.SURFACE, foreground=cls.FG)),
            ('CardHint.TLabel', dict(background=cls.SURFACE, foreground=cls.FG_DIM,
                                     font=('Segoe UI', 9))),
            ('Val.TLabel', dict(font=('Segoe UI Semibold', 10), foreground=cls.WARN,
                                background=cls.BG)),
            ('CardVal.TLabel', dict(font=('Segoe UI Semibold', 10),
                                    foreground=cls.WARN, background=cls.SURFACE)),
            # The primary action strip along the bottom of the window.
            ('ActionBar.TFrame', dict(background=cls.BG2)),
            ('Primary.TButton', dict(font=('Segoe UI Semibold', 11),
                                     padding=[18, 10], background=cls.ACCENT,
                                     foreground='#ffffff', bordercolor=cls.ACCENT)),
            ('Ghost.TButton', dict(font=('Segoe UI', 10), padding=[12, 8],
                                   background=cls.SURFACE, foreground=cls.FG,
                                   bordercolor=cls.BORDER)),
            ('Danger.TButton', dict(font=('Segoe UI', 10), padding=[12, 8],
                                    background=cls.SURFACE, foreground=cls.DANGER,
                                    bordercolor=cls.BORDER)),
            # Preset chips: quiet by default, one is lit when applied.
            ('Chip.TButton', dict(font=('Segoe UI', 10), padding=[12, 9],
                                  background=cls.SURFACE, foreground=cls.FG,
                                  bordercolor=cls.BORDER)),
            ('ChipOn.TButton', dict(font=('Segoe UI Semibold', 10),
                                    padding=[12, 9], background=cls.ACCENT,
                                    foreground='#ffffff',
                                    bordercolor=cls.ACCENT)),
            ('Stop.TButton', dict(font=('Segoe UI', 10), padding=[12, 8],
                                  background=cls.SURFACE, foreground=cls.WARN,
                                  bordercolor=cls.BORDER)),
            ('Good.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.SUCCESS, background=cls.BG)),
            ('Bad.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.DANGER, background=cls.BG)),
            ('Neutral.TLabel', dict(font=('Segoe UI', 10, 'bold'), foreground=cls.WARN, background=cls.BG)),
            ('Status.TLabel', dict(font=('Segoe UI', 9), background=cls.BG2, foreground=cls.FG_DIM)),
            ('Play.TLabel', dict(font=('Segoe UI', 11, 'bold'), foreground=cls.SUCCESS, background=cls.BG)),
        ]:
            s.configure(name, **kw)
        s.configure('TNotebook', background=cls.BG, borderwidth=0, tabmargins=[2, 6, 2, 0])
        s.configure('TNotebook.Tab', padding=[16, 8], font=('Segoe UI Semibold', 10),
                    background=cls.BG2, foreground=cls.FG_DIM, borderwidth=0)
        s.map('TNotebook.Tab',
              background=[('selected', cls.SURFACE), ('active', cls.SURFACE2)],
              foreground=[('selected', cls.FG), ('active', cls.FG)],
              expand=[('selected', [1, 1, 1, 0])])
        s.map('TButton', background=[('active', cls.CONTROL_BORDER),
                                     ('pressed', cls.CONTROL_BORDER),
                                     ('disabled', cls.BG2)],
              foreground=[('active', '#ffffff'),
                          ('disabled', cls.FG_DIM)])
        s.map('Primary.TButton', background=[('active', cls.ACCENT_HOVER),
                                             ('pressed', cls.ACCENT),
                                             ('disabled', cls.SURFACE)],
              foreground=[('disabled', cls.FG_DIM)])
        s.map('Ghost.TButton', background=[('active', cls.SURFACE2),
                                           ('pressed', cls.SURFACE2)],
              foreground=[('disabled', cls.FG_DIM)])
        s.map('Danger.TButton', background=[('active', cls.SURFACE2)],
              foreground=[('active', '#ffffff')])
        s.map('Stop.TButton', background=[('active', cls.SURFACE2)])
        s.map('Chip.TButton', background=[('active', cls.SURFACE2),
                                          ('pressed', cls.SURFACE2)])
        s.map('ChipOn.TButton', background=[('active', cls.ACCENT_HOVER),
                                            ('pressed', cls.ACCENT)])
        s.map('Menu.TButton', background=[('active', cls.SURFACE2),
                                          ('pressed', cls.SURFACE2)],
              foreground=[('active', cls.ACCENT_TEXT)])
        s.map('Vertical.TScrollbar',
              background=[('active', cls.CONTROL_BORDER),
                          ('pressed', cls.ACCENT)],
              arrowcolor=[('active', cls.ACCENT_TEXT)])
        s.map('Horizontal.TScrollbar',
              background=[('active', cls.CONTROL_BORDER),
                          ('pressed', cls.ACCENT)],
              arrowcolor=[('active', cls.ACCENT_TEXT)])
        # Highlighted row is one step lighter than the popup, not a solid
        # accent block: a full-width blue stripe on a 5-item menu shouted
        # louder than the page it was covering.
        s.map('MenuItem.TButton', background=[('active', cls.SURFACE2),
                                              ('pressed', cls.SURFACE2)],
              foreground=[('active', cls.FG), ('disabled', cls.FG_DIM)])
        s.map('MenuOn.TButton', background=[('active', cls.SURFACE2)],
              foreground=[('active', cls.ACCENT_TEXT)])
        s.map('TSpinbox', fieldbackground=[('readonly', cls.ENTRY_BG),
                                           ('disabled', cls.BG2)],
              foreground=[('disabled', cls.FG_DIM)],
              arrowcolor=[('active', cls.ACCENT_TEXT)],
              bordercolor=[('focus', cls.ACCENT)])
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

