"""
ACE2-ERA5's initial conditions and forcing, from a shared copy.

earth2studio's ACE2ERA5Data downloads ACE2's files from HuggingFace
(allenai/ACE2-ERA5) into the data cache, which InferStudio gives each run
for itself and removes afterwards. The forcing is one file a year (about
0.55 GB, 1940-2022), so every run would download it again. This keeps the
files with the weights, in the shared model cache, and reads them from there.

Like CAMulator's forcing, only group nvst0001 can write the shared cache.
A run by a member saves any file it lacks there; anyone else's run
downloads it into its own cache, as earth2studio would.

    from ace2Data import SharedACE2ERA5Data
    data = SharedACE2ERA5Data()                       # initial conditions
    forcing = SharedACE2ERA5Data(mode="forcing")      # for ACE2ERA5.load_model
"""

import os

from earth2studio.data import ACE2ERA5Data
from earth2studio.data.utils import prep_data_inputs


class SharedACE2ERA5Data(ACE2ERA5Data):

    @property
    def shared_cache(self):
        return os.path.join(os.environ["EARTH2STUDIO_MODEL_CACHE"], "ace2era5_data")

    def __call__(self, time, variable):
        time_list, _ = prep_data_inputs(time, variable)
        for year in sorted({t.year for t in time_list}):
            self._link_shared(self._filename(year))
        return super().__call__(time, variable)

    def _filename(self, year):
        if self._mode == "forcing":
            return f"forcing_data/forcing_{year}.nc"
        return f"initial_conditions/ic_{year}.nc"

    def _link_shared(self, filename):
        """Put the shared copy of a file where ACE2ERA5Data looks for it,
        saving it to the shared cache first if this user can."""
        shared = os.path.join(self.shared_cache, filename)
        if not os.path.isfile(shared):
            folder = os.path.dirname(shared)
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError:
                return
            if not os.access(folder, os.W_OK):
                return
            # Downloaded under a temporary name, so a download cut off
            # partway is never mistaken for the file.
            part = f"{shared}.part-{os.getpid()}"
            try:
                self._hf_fs.get_file(f"{self._HF_REPO_ID}/{filename}", part)
                os.chmod(part, 0o664)
                os.replace(part, shared)
            except Exception as e:
                print(f"WARNING: couldn't save {filename} to the shared cache: {e!r}",
                      flush=True)
                if os.path.exists(part):
                    os.remove(part)
                return
        local = os.path.join(self.cache, filename)
        if not os.path.exists(local):
            os.makedirs(os.path.dirname(local), exist_ok=True)
            os.symlink(shared, local)
