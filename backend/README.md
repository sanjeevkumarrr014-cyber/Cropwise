# CropWise

A local Flask app that recommends a crop from soil nutrients and growing conditions using the supplied crop recommendation dataset.

## Run on Windows

1. Install Python 3.10 or later and make sure `python` is available in PowerShell.
2. Open PowerShell in this `backend` folder.
3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the app:

   ```powershell
   python app.py
   ```

5. Open <http://127.0.0.1:5000> in your browser.

The app trains its random-forest model from `Crop_recommendation.csv` when it starts. Keep that CSV beside `app.py`. Inputs outside the dataset's observed feature ranges are rejected instead of extrapolated.

The holdout accuracy shown in the app is measured on a stratified 20% split with a fixed random seed. The confidence shown for an individual recommendation is the model's predicted class probability, not a guarantee of crop success or yield.

## Publish a phone-accessible version

The local address `127.0.0.1:5000` is only accessible from the computer running the app. To get a link that can be opened on a phone:

1. Publish this `backend` folder as a GitHub repository using GitHub Desktop. Include `app.py`, `requirements.txt`, `render.yaml`, `Crop_recommendation.csv`, and the `static` and `templates` folders. The GitHub repository can stay private; do not upload passwords or API keys.
2. In Render, choose **New → Blueprint**, connect the GitHub repository, and deploy the `render.yaml` configuration.
3. Wait for the deployment to finish, then open the Render service URL on your phone. The phone needs internet access.

The free hosting plan may pause the service after inactivity, so open and test the link shortly before a presentation. Keep the local Windows instructions above for development.
