import sys, time, logging
from pathlib import Path
from datetime import datetime
import pandas as pd
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

sys.path.append(str(Path(__file__).parent.parent / 'src'))
from preprocessing import load_train_data, run_preproc
from scorer import make_pred
from analysis import save_top_features, save_density_plot

LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_DIR / 'service.log'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class ProcessingService:
    def __init__(self):
        self.input_dir = Path('input')
        self.output_dir = Path('output')
        self.input_dir.mkdir(exist_ok=True)
        self.output_dir.mkdir(exist_ok=True)
        self.train = load_train_data()
        logger.info('Service ready')

    def process(self, file_path):
        file_path = Path(file_path)
        logger.info(f'Processing {file_path.name}')
        try:
            cols = ['transaction_time', 'merch', 'cat_id', 'amount', 'gender', 'one_city', 'us_state',
                    'lat', 'lon', 'population_city', 'jobs', 'merchant_lat', 'merchant_lon']
            dtypes = {c: 'float32' for c in ['amount', 'lat', 'lon', 'population_city', 'merchant_lat', 'merchant_lon']}
            df = pd.read_csv(file_path, usecols=cols, dtype=dtypes, engine='c')

            processed = run_preproc(self.train, df)
            submission = make_pred(processed, file_path)

            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            out_path = self.output_dir / f'predictions_{ts}_{file_path.name}'
            submission.to_csv(out_path, index=False)
            logger.info(f'Predictions saved to {out_path.name}')

            save_top_features(self.output_dir, processed.columns.tolist())
            save_density_plot(self.output_dir, submission['prediction'].values)

            logger.info(f'Done {file_path.name}')
        except Exception as e:
            logger.error(f'Error in {file_path.name}: {e}', exc_info=True)

class Handler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service
    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith('.csv'):
            self.service.process(event.src_path)

def process_existing(service):
    for f in service.input_dir.glob('*.csv'):
        service.process(f)

if __name__ == '__main__':
    logger.info('Starting service')
    svc = ProcessingService()
    process_existing(svc)
    obs = Observer()
    obs.schedule(Handler(svc), str(svc.input_dir), recursive=False)
    obs.start()
    logger.info(f'Watching {svc.input_dir}')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        obs.stop()
    obs.join()