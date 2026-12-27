# konyok-mdf

The model definition format (MDF): a model is data.

An MDF is a strict YAML document that describes everything about a model except
its weights: schema, hyper-parameters, layer kinds, quirks and tensor layout.
`konyok-mdf` parses the document, applies overrides and patches, expands it to a
typed description and binds it to the weight file. All of this happens before a
single weight byte is read, so adding a model means adding a YAML file.

## Features

This crate has no feature flags.