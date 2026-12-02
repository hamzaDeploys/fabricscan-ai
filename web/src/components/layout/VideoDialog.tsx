import { Download, X } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";

import { DOWNLOADS } from "../../config/site";

const VideoContext = createContext<{ open: () => void; src: string }>({ open: () => undefined, src: DOWNLOADS.video });

/**
 * A presentation video in a popup. The player only exists while the popup is open, so the file loads on demand.
 * Part A uses the defaults; Part B passes its own file and title.
 */
export function VideoProvider({
  children,
  src = DOWNLOADS.video,
  title = "FabricScan AI: project presentation",
}: {
  children: ReactNode;
  src?: string;
  title?: string;
}) {
  const [open, setOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const openVideo = useCallback(() => setOpen(true), []);

  useEffect(() => {
    if (open) dialog.current?.showModal();
    else dialog.current?.close();
  }, [open]);

  return (
    <VideoContext.Provider value={{ open: openVideo, src }}>
      {children}
      <dialog
        ref={dialog}
        className="video-dialog dark"
        aria-labelledby="video-title"
        data-testid="video-dialog"
        onClose={() => setOpen(false)}
        onClick={(e) => e.target === e.currentTarget && setOpen(false)}
      >
        {open && (
          <div>
            <div className="flex items-center justify-between gap-3 border-b border-line py-2 pr-2 pl-4 sm:pl-5">
              <h2 id="video-title" className="truncate font-display text-sm font-semibold text-ink sm:text-base">
                {title}
              </h2>
              <div className="flex shrink-0 items-center gap-1">
                <a href={src} download className="btn btn-ghost px-2.5" aria-label="Download the video" title="Download the video">
                  <Download className="size-5" aria-hidden="true" />
                </a>
                <button type="button" className="btn btn-ghost px-2.5" aria-label="Close video" title="Close" onClick={() => setOpen(false)}>
                  <X className="size-5" aria-hidden="true" />
                </button>
              </div>
            </div>
            <video
              src={src}
              controls
              autoPlay
              playsInline
              data-testid="video-player"
              className="block aspect-video max-h-[calc(100dvh-6rem)] w-full bg-black"
            />
          </div>
        )}
      </dialog>
    </VideoContext.Provider>
  );
}

/** Props for a link that plays the video in the popup. Crawlers and "open in new tab" still get the file itself. */
export function useVideoLink() {
  const { open, src } = useContext(VideoContext);
  return {
    href: src,
    onClick: (e: MouseEvent) => {
      e.preventDefault();
      open();
    },
  };
}
