import os
import ipywidgets as widgets
from IPython.display import display
from IPython import get_ipython

class FolderSelector:
    def __init__(self, data_path, name='Dataset', persist_key='dataset_name', skip_hidden=True):
        self.data_path   = data_path
        self.name        = name
        self.persist_key = persist_key
        self.skip_hidden = skip_hidden

        # notebook global namespace to persist the value across cells
        ipy = get_ipython()
        self.ns = ipy.user_ns if ipy else globals()

        # list folders
        self.folders = self._scan_folders()

        # widgets
        self.selector = widgets.Combobox(
            options=self.folders,
            description=self.name,
            placeholder=f'Type or select a {self.name} folder',
            ensure_option=True,
            disabled=False,
            tooltip=f"Pick a folder from {self.data_path}",
        )
        self.selector.style.description_width = '90px'

        self.comment = widgets.HTML(
            value="&nbsp;💡 <i>Select a dataset folder.</i>",
            layout=widgets.Layout(margin='0 0 0 10px')
        )
        self.row = widgets.HBox([self.selector, self.comment])

        # preselect previous value if available
        prev = self.ns.get(self.persist_key, None)
        if prev and prev in self.folders:
            self.selector.value = prev
            self.comment.value  = f"&nbsp;✅ Selected: <b>{prev}</b>"

        # observe changes
        self.selector.observe(self._on_change, names='value')

    def _scan_folders(self):
        try:
            items = [
                f for f in os.listdir(self.data_path)
                if os.path.isdir(os.path.join(self.data_path, f))
            ]
            if self.skip_hidden:
                items = [f for f in items if not f.startswith('.')]
            return sorted(items, key=str.casefold)
        except OSError as e:
            self.comment.value = f"&nbsp;⚠️ <i>Cannot read {self.data_path}: {e}</i>"
            return []

    def _on_change(self, change):
        if change['name'] == 'value' and change['type'] == 'change':
            val = change['new']
            if val:
                # persist in notebook globals
                self.ns[self.persist_key] = val
                self.comment.value = f"&nbsp;✅ Selected: <b>{val}</b>"
            else:
                self.comment.value = "&nbsp;💡 <i>Select a dataset folder.</i>"

    def display(self):
        display(self.row)
        return self

    def getValue(self):
        """Return current selection; falls back to persisted value if widget empty."""
        val = getattr(self.selector, 'value', None)
        if val not in (None, ''):
            return val
        return self.ns.get(self.persist_key, None)

    def setValue(self, name):
        """Programmatically set selection (only if folder exists)."""
        if name in self.folders:
            self.selector.value = name
        else:
            self.comment.value = f"&nbsp;⚠️ '<b>{name}</b>' not found in {self.data_path}."

