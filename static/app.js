var runBtn = document.getElementById('run');

runBtn.onclick = function () {
    var ref = document.getElementById('ref').files[0];
    var test = document.getElementById('test').files[0];
    var model = document.querySelector('input[name="model"]:checked').value;

    document.getElementById('results').innerHTML = '';
    document.getElementById('error').innerHTML = '';

    if (!ref || !test) {
        document.getElementById('error').innerHTML = 'Select both images.';
        return;
    }

    runBtn.disabled = true;
    runBtn.textContent = 'Running...';

    var form = new FormData();
    form.append('reference_image', ref);
    form.append('test_image', test);
    form.append('model', model);

    fetch('/api/benchmark', {method: 'POST', body: form})
        .then(function (res) { return res.json(); })
        .then(function (data) {
            runBtn.disabled = false;
            runBtn.textContent = 'Run Benchmark';

            if (data.success) {
                var r = data.results;
                document.getElementById('results').innerHTML =
                    '<table>' +
                    '<tr><th>Similarity Score</th><td>' + r.similarity_score.toFixed(4) + '</td></tr>' +
                    '<tr><th>Inference Time</th><td>' + r.inference_time_ms + ' ms</td></tr>' +
                    '<tr><th>Embedding Dimension</th><td>' + r.embedding_dimension + '</td></tr>' +
                    '<tr><th>Model Size</th><td>' + formatBytes(r.model_size_bytes) + '</td></tr>' +
                    '<tr><th>Estimated FPS</th><td>' + r.estimated_fps.toFixed(1) + '</td></tr>' +
                    '<tr><th>Preprocessing Time</th><td>' + r.preprocessing_ms + ' ms</td></tr>' +
                    '<tr><th>Total Time</th><td>' + r.total_time_ms + ' ms</td></tr>' +
                    '<tr><th>Decision</th><td>' + r.decision + '</td></tr>' +
                    '</table>';
            } else {
                document.getElementById('error').innerHTML = data.error || 'Error.';
            }
        })
        .catch(function (e) {
            runBtn.disabled = false;
            runBtn.textContent = 'Run Benchmark';
            document.getElementById('error').innerHTML = 'Request failed: ' + e.message;
        });
};

function formatBytes(b) {
    if (b === 0) return '0 B';
    var k = 1024;
    var sizes = ['B', 'KB', 'MB'];
    var i = Math.floor(Math.log(b) / Math.log(k));
    return parseFloat((b / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}
