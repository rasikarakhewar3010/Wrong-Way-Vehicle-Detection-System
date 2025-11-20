import React from 'react';
import VideoUpload from './VideoUpload';
function App(){
  return (
    <div style={{padding:20, fontFamily:'Arial'}}>
      <h2>Vehicle Direction Demo</h2>
      <p>Upload a short video (20-60s). Draw lane direction on the first frame then press Submit.</p>
      <VideoUpload />
    </div>
  );
}
export default App;
