/**
 * ============================================================
 *  DELTA FORCING DEMO — CENTRAL CONFIGURATION FILE
 *  Edit ONLY this file to update all trial data, paper info,
 *  and site settings. No other file needs to be touched.
 * ============================================================
 */

const config = {

  // ----------------------------------------------------------
  // SITE SETTINGS
  // ----------------------------------------------------------
  site: {
    title: "Delta Forcing",
    description: "Steering Against Conditional Bias for Interactive Multi-Event Streaming Video Generation",

    /**
     * GitHub Pages base path.
     *
     * - If your repo is:  github.com/yourname/delta-forcing-demo
     *   and it deploys to yourname.github.io/delta-forcing-demo
     *   → set baseUrl: "/delta-forcing-demo"
     *
     * - If it deploys to yourname.github.io (root)
     *   → set baseUrl: ""
     *
     * Used to resolve asset paths correctly under a sub-path.
     */
    baseUrl: "/delta-forcing-demo",

    favicon: null,          // e.g. "assets/favicon.ico"
    ogImage: null,          // e.g. "assets/og-image.png"  (Open Graph preview)
  },

  // ----------------------------------------------------------
  // PAPER METADATA
  // ----------------------------------------------------------
  paper: {
    title: "Delta Forcing: Trust Region Steering for Interactive Autoregressive Video Generation",
    subtitle: "ECCV 2026",                        // conference / journal
    venue: "European Conference on Computer Vision 2026",

    authors: [
      { name: "Author One",   affiliation: "University of XYZ",  url: null },
      { name: "Author Two",   affiliation: "Research Lab ABC",   url: null },
      { name: "Author Three", affiliation: "University of XYZ",  url: null },
    ],

    /**
     * Short abstract shown in the hero section.
     * Use \n to break paragraphs.
     */
    abstract:
      "We present Delta Forcing, a novel framework for interactive streaming video generation that achieves " +
      "superior temporal consistency while enabling fluid, real-time responses to evolving text prompts. " +
      "Unlike prior methods that regenerate frames independently or reprocess entire latent sequences, " +
      "Delta Forcing injects structured residual deltas into the diffusion latent space, preserving " +
      "scene continuity while steering generation toward new prompts with minimal latency.",

    /**
     * Bullet-point contributions shown in the "Our Contributions" section.
     * Each entry has: icon (emoji or null), title, description.
     */
    contributions: [
      {
        icon: "⚡",
        title: "Delta Forcing Mechanism",
        description:
          "A lightweight latent-delta injection module that steers video generation toward new " +
          "text prompts without full re-encoding, enabling real-time interactive control.",
      },
      {
        icon: "🎞️",
        title: "Temporal Consistency",
        description:
          "By operating on residuals rather than full latents, our method preserves scene structure " +
          "and texture across prompt transitions, eliminating the flickering artifacts seen in baselines.",
      },
      {
        icon: "🔄",
        title: "Seamless Prompt Transitions",
        description:
          "Delta Forcing smoothly interpolates between prompts in latent space, producing natural " +
          "semantic transitions rather than abrupt scene cuts.",
      },
      {
        icon: "📈",
        title: "State-of-the-Art Results",
        description:
          "Across 12 diverse streaming scenarios, Delta Forcing outperforms prior interactive " +
          "generation methods on temporal consistency, CLIP alignment, and user preference scores.",
      },
    ],

    /**
     * Optional teaser figure shown below the abstract.
     * Set to null to hide.
     */
    teaserImage: null,            // e.g. "assets/teaser.png"
    teaserCaption: null,          // e.g. "Overview of the Delta Forcing pipeline."

    /**
     * Paper links shown as buttons in the hero.
     * Set any to null to hide the corresponding button.
     */
    links: {
      paper:        null,    // e.g. "https://arxiv.org/abs/..."
      arxiv:        "https://arxiv.org/abs/2605.14382",
      github:       null,    // e.g. "https://github.com/yourname/delta-forcing"
      checkpoints:  null,    // e.g. "https://huggingface.co/yourname/delta-forcing"
      poster:       null,
      video:        null,    // overview / teaser video
    },
  },

  // ----------------------------------------------------------
  // METHOD DEFINITIONS
  // Order here determines left-to-right column order in the
  // trial viewer. Must match methodId values in trials below.
  // ----------------------------------------------------------
  methods: [
    {
      id:          "longlive",
      name:        "LongLive",
      shortName:   "LongLive",
      badge:       "Baseline",
      color:       "#dc2626",   // red
      description: "LongLive baseline.",
    },
    {
      id:          "memflow",
      name:        "MemFlow",
      shortName:   "MemFlow",
      badge:       "Baseline",
      color:       "#d97706",   // amber
      description: "MemFlow baseline.",
    },
    {
      id:          "reward_forcing",
      name:        "Reward Forcing",
      shortName:   "RewardF",
      badge:       "Baseline",
      color:       "#059669",   // green
      description: "Reward Forcing baseline.",
    },
    {
      id:          "delta_forcing",
      name:        "Delta Forcing",
      shortName:   "Ours",
      badge:       "Ours",
      color:       "#2563eb",   // blue — visual highlight color
      description: "Our proposed method with latent delta injection.",
    },
  ],

  // ----------------------------------------------------------
  // TRIAL DATA
  // 12 trials × 6 prompts × 4 methods
  //
  // Video paths are relative to the repo root.
  // Example: "videos/trial01/delta_forcing.mp4"
  //
  // Set poster to a thumbnail image path or null.
  // promptInterval (seconds) defaults to 10 if omitted.
  // ----------------------------------------------------------
  trials: [

    // ── Trial 1 ─────────────────────────────────────────────
    {
      id: 1,
      title: "Coastal Sunrise to Storm",
      description: "Transition from a calm coastal dawn through gathering clouds to a dramatic ocean storm.",
      promptInterval: 10,   // seconds per prompt
      prompts: [
        "A serene coastal beach at sunrise, gentle waves, soft golden light",
        "The morning sky fills with high cirrus clouds, light wind picks up",
        "Dark storm clouds roll in from the horizon, waves grow larger",
        "Heavy rain begins, lightning strikes in the distance over the ocean",
        "The storm peaks, massive waves crash against rocky cliffs",
        "The storm slowly clears, a rainbow appears over calm waters",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial01/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial01/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial01/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial01/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 2 ─────────────────────────────────────────────
    {
      id: 2,
      title: "Forest Day to Night",
      description: "A dense temperate forest cycling from bright midday to deep starlit midnight.",
      promptInterval: 10,
      prompts: [
        "A lush temperate forest at noon, dappled sunlight through leaf canopy",
        "The afternoon light turns golden, long shadows stretch through the trees",
        "Dusk settles, the forest glows amber and purple, fireflies begin to appear",
        "Twilight deepens, the forest floor is dim, stars emerge above the canopy",
        "Full night, a bright full moon illuminates silver foliage",
        "Midnight forest, bioluminescent fungi glow softly on mossy logs",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial02/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial02/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial02/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial02/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 3 ─────────────────────────────────────────────
    {
      id: 3,
      title: "Urban Street Through Seasons",
      description: "A city street corner progresses through spring, summer, autumn, and winter.",
      promptInterval: 10,
      prompts: [
        "A busy city street in spring, cherry blossom trees lining the sidewalk",
        "Summer heat haze on the asphalt, crowds in light clothing, bright sun",
        "Early autumn, leaves turning orange and red, a light breeze",
        "Late autumn, bare trees, fallen leaves on wet pavement after rain",
        "First winter snow, the street quieted, footprints in fresh snow",
        "Deep winter night, the street lit by warm shop windows and snowfall",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial03/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial03/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial03/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial03/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 4 ─────────────────────────────────────────────
    {
      id: 4,
      title: "Mountain Peak Across Weather",
      description: "A Himalayan-style peak through clear sky, fog, snow squall, and alpenglow.",
      promptInterval: 10,
      prompts: [
        "A towering snow-capped mountain peak under a crystal clear blue sky",
        "Thin clouds begin to wrap around the summit, wind whips the snow",
        "Thick fog rolls up the valley, the peak disappears into grey mist",
        "A sudden snow squall, visibility drops, the rock face barely visible",
        "The squall clears, the peak re-emerges in brilliant alpenglow at dusk",
        "Night falls on the mountain, starry sky above the moonlit glacier",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial04/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial04/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial04/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial04/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 5 ─────────────────────────────────────────────
    {
      id: 5,
      title: "River Source to Delta",
      description: "Follow a river from its high-altitude source spring through rapids, valley, and into the sea.",
      promptInterval: 10,
      prompts: [
        "A crystal mountain spring bubbling up between mossy rocks at high altitude",
        "The spring becomes a fast brook tumbling down a steep rocky slope",
        "The brook widens into a rushing river carving through a narrow canyon",
        "The river slows into a broad meandering valley with green banks",
        "The river delta fans out, channels splitting through reedy wetlands",
        "The delta meets the sea, muddy water mixing with ocean blue at sunset",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial05/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial05/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial05/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial05/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 6 ─────────────────────────────────────────────
    {
      id: 6,
      title: "Cyberpunk City at Night",
      description: "A neon-drenched futuristic city transitions through rain, fog, and a high-speed chase.",
      promptInterval: 10,
      prompts: [
        "A futuristic cyberpunk city at night, neon signs reflecting on wet streets",
        "Heavy rain begins, neon lights shimmer in puddles, pedestrians with umbrellas",
        "A flying vehicle chase between skyscrapers, light trails in the rain",
        "Dense fog rolls through the city corridors, neon halos in the mist",
        "A massive holographic advertisement activates, illuminating the fog",
        "The rain stops, city gleams clean, dawn light begins to color the sky",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial06/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial06/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial06/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial06/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 7 ─────────────────────────────────────────────
    {
      id: 7,
      title: "Desert Landscape Transformation",
      description: "An arid desert moves from scorching noon through a sandstorm to a spectacular sunset.",
      promptInterval: 10,
      prompts: [
        "A vast desert with towering red sandstone buttes under a blazing midday sun",
        "Heat shimmer distorts the horizon, a lone cactus in the foreground",
        "Wind picks up, sand begins to move along the ground in golden sheets",
        "A full sandstorm engulfs the landscape, visibility near zero, orange sky",
        "The storm passes, sand settles, the buttes re-emerge in the clear air",
        "Desert sunset, the sky blazes red and purple, long shadows from the buttes",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial07/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial07/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial07/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial07/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 8 ─────────────────────────────────────────────
    {
      id: 8,
      title: "Underwater Reef to Abyss",
      description: "Dive from a vibrant coral reef through open ocean into the deep sea.",
      promptInterval: 10,
      prompts: [
        "A vibrant shallow coral reef, colorful fish darting through bright coral",
        "Moving deeper, the reef gives way to open sandy bottom, larger fish school",
        "The seafloor drops away, open mid-water, shafts of sunlight fading",
        "Deeper still, a blue twilight zone, bioluminescent jellyfish drifting",
        "The abyssal zone, pitch dark except for bioluminescent creatures",
        "A deep-sea hydrothermal vent, alien landscape glowing with superheated minerals",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial08/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial08/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial08/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial08/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 9 ─────────────────────────────────────────────
    {
      id: 9,
      title: "Space Station to Planet Surface",
      description: "Travel from an orbiting space station view, through atmospheric entry, to a landing.",
      promptInterval: 10,
      prompts: [
        "A sleek space station orbiting Earth, the planet curving below, stars beyond",
        "A spacecraft detaches, beginning de-orbit burn, Earth looming larger",
        "Atmospheric entry, plasma glow around the capsule, blue-white streaks",
        "The parachute deploys, a green alien landscape visible far below",
        "The capsule descends through clouds, a vast jungle canopy approaching",
        "Landing in a lush extraterrestrial jungle, strange flora surrounding the craft",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial09/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial09/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial09/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial09/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 10 ────────────────────────────────────────────
    {
      id: 10,
      title: "Ancient Ruin Through Time",
      description: "A Greek temple cycles from ancient construction to ruin to modern excavation.",
      promptInterval: 10,
      prompts: [
        "An ancient Greek temple newly completed, white marble gleaming in sunlight",
        "Centuries pass, the temple in its prime, worshippers and market activity",
        "Earthquake damage cracks the marble, columns begin to lean",
        "Overgrown with vines, half-collapsed, a medieval village nearby",
        "The ruin as it looks today, a tourist site under afternoon light",
        "An archaeological dig at night, floodlit excavation revealing buried details",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial10/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial10/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial10/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial10/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 11 ────────────────────────────────────────────
    {
      id: 11,
      title: "Studio to Wilderness",
      description: "An indoor photography studio scene morphs through styles into open wilderness.",
      promptInterval: 10,
      prompts: [
        "A minimalist photography studio, white cyclorama, soft box lighting",
        "The studio walls fade, replaced by a misty morning meadow at dawn",
        "The meadow opens into a wide prairie, tall grasses swaying in wind",
        "The prairie becomes a pine forest, shafts of light through the canopy",
        "The forest edge meets a lake, reflections of mountains in still water",
        "Panoramic mountain wilderness vista at golden hour, vast and untouched",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial11/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial11/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial11/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial11/reward_forcing.mp4",    poster: null },
      ],
    },

    // ── Trial 12 ────────────────────────────────────────────
    {
      id: 12,
      title: "Abstract Art Style Transfer",
      description: "A neutral scene progressively transitions through different visual art styles.",
      promptInterval: 10,
      prompts: [
        "A simple garden scene, photorealistic style, afternoon light on green grass",
        "The same garden rendered in the style of impressionist oil painting",
        "Transitioning to a watercolor wash style, soft edges, bleeding colors",
        "A bold graphic novel / comic art style, strong outlines and flat colors",
        "The scene rendered in pencil sketch style, hatching and cross-hatching",
        "Abstract expressionist style, bold brushstrokes, color field, gestural marks",
      ],
      videos: [
        { methodId: "delta_forcing", src: "videos/trial12/delta_forcing.mp4", poster: null },
        { methodId: "longlive",    src: "videos/trial12/longlive.mp4",    poster: null },
        { methodId: "memflow",    src: "videos/trial12/memflow.mp4",    poster: null },
        { methodId: "reward_forcing",    src: "videos/trial12/reward_forcing.mp4",    poster: null },
      ],
    },

  ], // end trials

}; // end config

export default config;
