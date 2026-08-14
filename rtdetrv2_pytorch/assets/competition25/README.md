# Competition-25 RemoteCLIP assets

The checked-in, user-generated competition assets are:

- `remoteclip_prototypes_comp25_tensor.pth`
- `remoteclip_prompts_comp25.json`

The converter validates their shape, class ids, class order, and names against
`configs/competition/sa_competition25.yml`. Their source-generation diagnostics
remain in the external WordEmbedding workspace; training only consumes these
two portable files.
