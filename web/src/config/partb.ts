/**
 * Part B (Assignment 3): Simple RNN vs LSTM review sentiment. Links work like site.ts: an empty link shows as
 * "Coming soon"; paste the full https:// link to activate it. The build copies every link into plain HTML on the
 * Part B page and into /project.json.
 */
import { SITE } from "./site";

const REPO = SITE.githubUrl;

export const PART_B = {
  name: "Part B · Review Sentiment",
  title: "Simple RNN vs LSTM",
  tagline: "Two recurrent networks read the same clothing reviews and sort them into Positive, Neutral and Negative",
  path: "/part-b/",
  githubUrl: `${REPO}/tree/main/part_b`,
  reportUrl: `${REPO}/blob/main/part_b/docs/REPORT.md`,
  presentationUrl: `${REPO}/blob/main/part_b/docs/Part_B_RNN_vs_LSTM_Presentation.pptx`,
  youtubeUrl: "",
  /**
   * The presentation video served by this site, like Part A: the "YouTube" buttons play it in a popup.
   * Put the MP4 at web/public/video/part-b-presentation.mp4 and set this to "/video/part-b-presentation.mp4".
   * While it is empty the buttons show "Coming soon" (or open youtubeUrl, if that is set).
   */
  videoFile: "/video/part-b-presentation.mp4",
  linkedinPostUrl: "",
  datasetUrl: "https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
  dataFolderUrl: `${REPO}/tree/main/part_b/data`,
  notebookUrl: `${REPO}/blob/main/part_b/scripts/train.py`,
};

/** Files served by this website (web/public/part-b, written by part_b/scripts/train.py). */
export const PART_B_FILES = {
  base: "/part-b/",
  rnn: "/part-b/rnn.onnx",
  lstm: "/part-b/lstm.onnx",
  vocab: "/part-b/vocab.json",
  metrics: "/part-b/metrics.json",
  examples: "/part-b/examples.json",
};
