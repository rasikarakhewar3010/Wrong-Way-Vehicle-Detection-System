// src/VideoUpload.jsx
import React, { useRef, useState, useEffect } from "react";
import axios from "axios";

/*
  Improved uploader that:
  - uploads to backend /process
  - shows upload progress
  - displays processed video returned by backend
  - fetches results JSON and shows summarized directions
*/

export default function VideoUpload() {
  const fileRef = useRef(null);
  const [fileName, setFileName] = useState(null);

  const [processing, setProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [message, setMessage] = useState("");

  const [videoUrl, setVideoUrl] = useState(null); // processed video HTTP URL
  const [jsonUrl, setJsonUrl] = useState(null);   // results JSON HTTP URL
  const [summary, setSummary] = useState(null);   // aggregated direction summary
  const [perObject, setPerObject] = useState(null); // per-object most common direction

  // If you want to store lane drawing, we can add canvas -> dataURL send
  // For now we just upload raw video.

  useEffect(() => {
    // reset when file changes
    return () => { /* cleanup if needed */ };
  }, []);

  const onFileChange = (e) => {
    setMessage("");
    setProgress(0);
    setVideoUrl(null);
    setJsonUrl(null);
    setSummary(null);
    setPerObject(null);
    const f = e.target.files && e.target.files[0];
    if (f) {
      setFileName(f.name);
    } else {
      setFileName(null);
    }
  };

  const handleUpload = async () => {
    const file = fileRef.current && fileRef.current.files[0];
    if (!file) {
      alert("Please select a video file first");
      return;
    }

    setProcessing(true);
    setMessage("Uploading and processing... (this may take a while)");
    setProgress(0);
    setVideoUrl(null);
    setJsonUrl(null);
    setSummary(null);
    setPerObject(null);

    const fd = new FormData();
    fd.append("video", file);

    try {
      const resp = await axios.post("http://localhost:5000/process", fd, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 10 * 60 * 1000, // 10 minutes
        onUploadProgress: (ev) => {
          if (ev.total) setProgress(Math.round((ev.loaded / ev.total) * 100));
        },
      });

      // backend returns absolute URLs (app.py now returns host_url + path)
      if (resp?.data?.outVideo) {
        const outVideo = resp.data.outVideo;
        const outJson = resp.data.resultsJson;

        setVideoUrl(outVideo);
        setJsonUrl(outJson);
        setMessage("Processing finished. Fetching results JSON...");

        // fetch JSON and compute summary
        try {
          const jresp = await axios.get(outJson, { timeout: 30 * 1000 });
          const jsonData = jresp.data;
          // jsonData expected shape: { "<id>": [ {frame, bbox, class, score, direction}, ... ], ... }
          const dirCounts = { forward: 0, backward: 0, left: 0, right: 0, stationary: 0, unknown: 0 };
          const perObj = {};

          Object.entries(jsonData).forEach(([id, frames]) => {
            // compute most common direction for this object (mode)
            const freq = {};
            for (const f of frames) {
              const d = (f.direction || "unknown").toLowerCase();
              freq[d] = (freq[d] || 0) + 1;
            }
            // choose mode
            let mode = "unknown";
            let best = 0;
            for (const [k, v] of Object.entries(freq)) {
              if (v > best) { best = v; mode = k; }
            }
            perObj[id] = { mode, frames: frames.length };

            // add to totals (count frames classified as a direction)
            for (const [k, v] of Object.entries(freq)) {
              if (dirCounts[k] === undefined) dirCounts[k] = 0;
              dirCounts[k] += v;
            }
          });

          setSummary(dirCounts);
          setPerObject(perObj);
          setMessage("Results loaded.");
        } catch (je) {
          console.error("Failed to fetch JSON:", je);
          setMessage("Processed video available but failed to fetch JSON: " + (je?.message || je));
        }
      } else {
        setMessage("Server returned no output URL.");
      }
    } catch (err) {
      console.error("Upload/process error:", err);
      const serverMsg = err?.response?.data?.details || err?.response?.data || err?.message;
      setMessage("Upload/processing failed: " + serverMsg);
    } finally {
      setProcessing(false);
      setProgress(0);
    }
  };

  const resetAll = () => {
    fileRef.current.value = null;
    setFileName(null);
    setVideoUrl(null);
    setJsonUrl(null);
    setSummary(null);
    setPerObject(null);
    setMessage("");
    setProgress(0);
  };

  return (
    <div style={{ maxWidth: 960, margin: "18px auto", fontFamily: "Inter, Arial, sans-serif" }}>
      <h2>Upload video — get annotated result</h2>
      <p style={{ color: "#444" }}>
        Select a short test video (recommended: MP4, under 100MB). Backend will run detection+tracking and return an annotated video and JSON results.
      </p>

      <div style={{ display: "flex", gap: 12, alignItems: "center", marginBottom: 12 }}>
        <input type="file" accept="video/*" ref={fileRef} onChange={onFileChange} />
        <button onClick={handleUpload} disabled={processing || !fileName} style={{ padding: "8px 12px" }}>
          {processing ? "Processing..." : "Upload & Process"}
        </button>
        <button onClick={resetAll} style={{ padding: "8px 12px" }}>Reset</button>
      </div>

      <div style={{ marginBottom: 12 }}>
        <div style={{ height: 10, background: "#eee", borderRadius: 6, overflow: "hidden" }}>
          <div style={{ width: `${progress}%`, height: "100%", background: "#4b8cff", transition: "width .2s" }} />
        </div>
        <div style={{ marginTop: 8, color: processing ? "#0066ff" : "#666" }}>{message || "Idle"}</div>
      </div>

      <div style={{ display: "flex", gap: 20, alignItems: "flex-start", flexWrap: "wrap" }}>
        <div style={{ flex: "1 1 480px", minWidth: 300 }}>
          <div style={{ border: "1px solid #eee", padding: 12, borderRadius: 8 }}>
            <div style={{ fontWeight: 600 }}>Processed Video</div>
            {videoUrl ? (
              <>
                <video src={videoUrl} controls style={{ width: "100%", marginTop: 8, borderRadius: 6 }} />
                <div style={{ marginTop: 8 }}>
                  <a href={videoUrl} target="_blank" rel="noreferrer">{videoUrl}</a>
                </div>
              </>
            ) : (
              <div style={{ marginTop: 8, color: "#888" }}>No processed video yet.</div>
            )}
          </div>
        </div>

        <div style={{ width: 320, minWidth: 220 }}>
          <div style={{ border: "1px solid #eee", padding: 12, borderRadius: 8 }}>
            <div style={{ fontWeight: 600 }}>Direction Summary</div>

            {summary ? (
              <div style={{ marginTop: 8 }}>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {["forward","backward","left","right","stationary","unknown"].map(k => (
                    <div key={k} style={{ padding: "6px 8px", borderRadius: 6, background: "#f7f9fc", fontSize: 13 }}>
                      <strong style={{ textTransform: "capitalize" }}>{k}</strong>: {summary[k] || 0}
                    </div>
                  ))}
                </div>

                <div style={{ marginTop: 12 }}>
                  <div style={{ fontWeight: 600 }}>Objects (mode direction)</div>
                  <div style={{ marginTop: 8 }}>
                    {perObject ? (
                      Object.entries(perObject).map(([id, meta]) => (
                        <div key={id} style={{ display: "flex", justifyContent: "space-between", padding: "6px 0", borderBottom: "1px dashed #f1f1f1" }}>
                          <div style={{ fontSize: 14 }}>ID {id} <span style={{ color: "#888", fontSize: 12 }}>({meta.frames} frames)</span></div>
                          <div style={{ textTransform: "capitalize", fontWeight: 700 }}>{meta.mode}</div>
                        </div>
                      ))
                    ) : (
                      <div style={{ color: "#888" }}>No object results yet.</div>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ marginTop: 8, color: "#888" }}>No results yet. After processing completes, JSON will be fetched and summarized here.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
