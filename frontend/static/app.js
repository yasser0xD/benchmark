(function () {
    'use strict';

    const refInput = document.getElementById('reference_image');
    const testInput = document.getElementById('test_image');
    const runBtn = document.getElementById('run-benchmark');
    const resultsCard = document.getElementById('results-card');
    const resultsContent = document.getElementById('results-content');
    const errorCard = document.getElementById('error-card');
    const errorMsg = document.getElementById('error-message');

    function getSelectedModel() {
        const checked = document.querySelector('input[name="model"]:checked');
        return checked ? checked.value : 'mobilefacenet';
    }

    function formatBytes(bytes) {
        if (bytes === 0) return '0 B';
        const k = 1024;
        const sizes = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    function previewImage(input, previewId) {
        const preview = document.getElementById(previewId);
        preview.innerHTML = '<span class="placeholder">No image selected</span>';

        if (input.files && input.files[0]) {
            const reader = new FileReader();
            reader.onload = function (e) {
                preview.innerHTML = '<img src="' + e.target.result + '" alt="Preview">';
            };
            reader.readAsDataURL(input.files[0]);
        }
    }

    refInput.addEventListener('change', function () {
        previewImage(this, 'ref-preview');
    });

    testInput.addEventListener('change', function () {
        previewImage(this, 'test-preview');
    });

    function renderResults(results) {
        resultsContent.innerHTML = '';

        const items = [
            { label: 'Similarity Score', value: results.similarity_score.toFixed(4), cls: '' },
            { label: 'Inference Time', value: results.inference_time_ms + ' ms', cls: '' },
            { label: 'Embedding Dimension', value: results.embedding_dimension, cls: '' },
            { label: 'Model Size', value: formatBytes(results.model_size_bytes), cls: '' },
            { label: 'Estimated FPS', value: results.estimated_fps.toFixed(1), cls: '' },
            { label: 'Preprocessing Time', value: results.preprocessing_ms + ' ms', cls: '' },
            { label: 'Total Time', value: results.total_time_ms + ' ms', cls: '' },
            {
                label: 'Decision',
                value: results.decision,
                cls: results.decision === 'MATCH' ? 'match' : 'no-match',
                full: true
            },
        ];

        items.forEach(function (item) {
            const div = document.createElement('div');
            div.className = 'result-item' + (item.full ? ' full-width' : '');
            div.innerHTML =
                '<div class="result-label">' + item.label + '</div>' +
                '<div class="result-value ' + item.cls + '">' + item.value + '</div>';
            resultsContent.appendChild(div);
        });
    }

    function showError(msg) {
        errorCard.style.display = 'block';
        errorMsg.textContent = msg;
    }

    function clearMessages() {
        resultsCard.style.display = 'none';
        errorCard.style.display = 'none';
    }

    runBtn.addEventListener('click', function () {
        clearMessages();

        if (!refInput.files[0]) {
            showError('Please select a reference image.');
            return;
        }
        if (!testInput.files[0]) {
            showError('Please select a test image.');
            return;
        }

        const model = getSelectedModel();
        runBtn.disabled = true;
        runBtn.textContent = 'Running...';

        var formData = new FormData();
        formData.append('reference_image', refInput.files[0]);
        formData.append('test_image', testInput.files[0]);
        formData.append('model', model);

        fetch('/api/benchmark', {
            method: 'POST',
            body: formData
        })
        .then(function (res) { return res.json(); })
        .then(function (data) {
            runBtn.disabled = false;
            runBtn.textContent = 'Run Benchmark';

            if (data.success) {
                renderResults(data.results);
                resultsCard.style.display = 'block';
            } else {
                showError(data.error || 'An unknown error occurred.');
            }
        })
        .catch(function (err) {
            runBtn.disabled = false;
            runBtn.textContent = 'Run Benchmark';
            showError('Request failed: ' + err.message);
        });
    });

})();
