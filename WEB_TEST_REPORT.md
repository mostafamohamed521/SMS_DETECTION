# Web validation
- Real local HTTP API via Python HTTP client: normal sample returned ham (99.8204% predicted class probability); spam sample returned spam (98.9217%); empty message rejected with HTTP 400.
- Browser UI: Chromium rendered inline copies of the actual HTML/CSS/JS and embedded reference-derived images. Sample responses were taken from the real model and injected only into the test browser. Both result states, About/Models/Dataset dialogs, whitespace validation, mobile width (390px), and no JavaScript errors passed.
- Limitation: the environment's browser policy blocked navigation to localhost and file URLs. A direct browser-to-local-API end-to-end test was not possible here. The packaged website has no mocked responses and calls the local API directly.
- The visual reconstruction uses the reference phone and logo graphics, with CSS layout, typography, and SVG background waves recreated; it is not pixel-identical.
