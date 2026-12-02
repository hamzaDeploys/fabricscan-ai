import { BrainCircuit, Code2, ExternalLink, FileText, Play, Presentation, Share2 } from "lucide-react";
import type { ComponentType, SVGProps } from "react";

import { GitHubIcon, YouTubeIcon } from "../../components/layout/icons";
import { SectionHeader } from "../../components/layout/SectionHeader";
import { useVideoLink } from "../../components/layout/VideoDialog";
import { PART_B, PART_B_FILES } from "../../config/partb";

interface Item {
  id: string;
  title: string;
  text: string;
  icon: ComponentType<SVGProps<SVGSVGElement>>;
  url: string;
  action: string;
  download?: boolean;
  video?: boolean; // plays in the popup (like Part A)
}

const ITEMS: Item[] = [
  { id: "github", title: "Source code", text: "part_b/ folder: data preparation, both models, training, evaluation and predict.py.", icon: GitHubIcon, url: PART_B.githubUrl, action: "Open on GitHub" },
  { id: "training", title: "Training script", text: "One script trains, compares and exports both models with the same settings.", icon: Code2, url: PART_B.notebookUrl, action: "View train.py" },
  { id: "lstm", title: "LSTM weights (ONNX)", text: "The model this page runs. Input: 128 token ids (int32). Output: 3 probabilities.", icon: BrainCircuit, url: PART_B_FILES.lstm, action: "Download", download: true },
  { id: "rnn", title: "Simple RNN weights (ONNX)", text: "Same input and output as the LSTM; Keras files are in part_b/weights/.", icon: BrainCircuit, url: PART_B_FILES.rnn, action: "Download", download: true },
  { id: "report", title: "Report", text: "Method, results, comparison and conclusions of Part B.", icon: FileText, url: PART_B.reportUrl, action: "Read the report" },
  { id: "slides", title: "Presentation", text: "The slides used in the video.", icon: Presentation, url: PART_B.presentationUrl, action: "Open slides" },
  PART_B.videoFile
    ? { id: "youtube", title: "Presentation video", text: "Walk-through of Part B with voice-over.", icon: YouTubeIcon, url: PART_B.videoFile, action: "YouTube", video: true }
    : { id: "youtube", title: "Presentation video", text: "Walk-through of Part B with voice-over.", icon: YouTubeIcon, url: PART_B.youtubeUrl, action: "Watch on YouTube" },
  { id: "linkedin", title: "LinkedIn post", text: "The project post on LinkedIn.", icon: Share2, url: PART_B.linkedinPostUrl, action: "Open post" },
];

export function Links() {
  const videoLink = useVideoLink();
  return (
    <section id="links" className="scroll-mt-20 py-20 sm:py-24">
      <div className="container-page">
        <SectionHeader eyebrow="Project links" title="Code, weights, report and video">
          Everything needed to check or re-run Part B. Metrics as JSON: <a className="text-brand underline" href={PART_B_FILES.metrics}>{PART_B_FILES.metrics}</a>.
        </SectionHeader>
        <ul className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {/* the LinkedIn card only appears once PART_B.linkedinPostUrl is filled in (no "Coming soon" for it) */}
          {ITEMS.filter((it) => it.id !== "linkedin" || it.url).map(({ id, title, text, icon: Icon, url, action, download, video }) => (
            <li key={id} className="card card-hover flex flex-col p-5">
              <span className="icon-tile size-10">
                <Icon className="size-5" aria-hidden="true" />
              </span>
              <h3 className="mt-4 font-display text-lg font-semibold text-ink">{title}</h3>
              <p className="mt-1.5 flex-1 text-sm leading-relaxed text-ink-2">{text}</p>
              {url ? (
                <a
                  data-testid={`partb-link-${id}`}
                  className={`btn mt-4 ${download || video ? "btn-primary" : "btn-secondary"}`}
                  {...(video ? videoLink : download ? { href: url, download: "" } : { href: url, target: "_blank", rel: "noopener noreferrer" })}
                >
                  {video ? <Play className="size-4" aria-hidden="true" /> : <ExternalLink className="size-4" aria-hidden="true" />} {action}
                </a>
              ) : (
                <span role="link" aria-disabled="true" data-testid={`partb-link-${id}`} className="btn btn-secondary mt-4 cursor-not-allowed opacity-60">
                  Coming soon
                </span>
              )}
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
