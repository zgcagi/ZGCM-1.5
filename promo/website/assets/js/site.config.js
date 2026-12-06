/* ZGCM-1.5 project page: site configuration.
   Every external link and every swappable media path lives here. */
window.ZGCM_CONFIG = {
  /* PAPER_URL: paste the arXiv abstract URL here once the listing is live,
     e.g. 'https://arxiv.org/abs/2612.01234'.
     The hero "Paper" button, the footer link and the BibTeX entry
     (eprint / archivePrefix / url) all update from this one value.
     While it is empty, the Paper button shows a "soon" badge. */
  PAPER_URL: 'https://github.com/zgcagi/ZGCM-1.5/blob/main/docs/ZGCM-1.5_Technical_Report.pdf',

  links: {
    code: 'https://github.com/zgcagi/ZGCM-1.5',
    model: 'https://huggingface.co/zgcagi/ZGCM-1.5-27B',
    data: 'https://huggingface.co/datasets/zgcagi/ZGCM-1.5-Data',
    /* Executable environments ship with the release; point this at their
       exact home if it differs from the code repository. */
    environments: 'https://github.com/zgcagi/ZGCM-1.5'
  },

  contact: {
    name: 'Yifei Shen',
    email: 'shenyifei@bza.edu.cn'
  },

  /* Intro video. The player appears as soon as the MP4 exists;
     until then the frame shows a designed placeholder. */
  video: {
    src: 'assets/video/zgcm15_intro.mp4?v=e457974f9ddb',
    captions: 'assets/video/zgcm15_intro.vtt?v=3b84b51b10e4',
    poster: 'assets/video/zgcm15_intro_poster.jpg?v=be2c0dbaa941'
  },

  /* Figure slots. Drop the files in place (same names) and they replace the
     placeholders automatically; change a path here to use another file. */
  figures: {
    teaser: 'assets/img/teaser.png?v=20261206a',
    dataMix: 'assets/img/data_mix.png?v=20261206a'
  }
};
